"""Redshift calibration tools in JAX: SOMs, direct and two-SOM calibration, 3sDir, and WL-modes.

Survey-agnostic pure functions on plain arrays:

1. Self-organising maps: batch training (`train_som`) and hard or soft assignment
   (`assign_som`, `asinh_distance_sq`, `fuzzy_prob`, `soft_cell_weights`) under
   both the Euclidean metric and DES's noise-aware asinh flux metric (`NoiseSOM`).
2. Single-SOM direct calibration (KiDS / UNIONS method): hierarchical cell grouping
   (`group_som_cells`), gold quality selection (`gold_threshold`, `gold_selection`),
   moment-conserving redshift deposition (`deposit_nz`), cell weights, and weighted
   tomographic `n(z)` (`direct_calibrate`, `direct_nz_from_group_weights`).
3. Two-SOM calibration (DES SOMPZ / Euclid): weighted deep-to-wide transfer matrix
   (`transfer_matrix`), deep-cell redshift distributions (`deep_cell_nz`), tomographic
   `n(z)` (`twosom_nz`, `twosom_calibrate`), and three-step Dirichlet sampling
   (`sample_3sdir`, `build_superphenotypes`, `sample_variance_lambda`) separating
   shot noise from sample variance.
4. Likelihood-aware compression of an `n(z)` ensemble into weak-lensing modes
   (`fit_nz_modes`, `NzModes`, `fisher_metric`, `observable_metric`) using exact
   JAX forward-mode derivatives (`jax.jvp`), plus a cosmic-shear observable and
   metric built on `narcissus.cosmology.theory` (`cosmic_shear_cls`, `cosmic_shear_metric`,
   `gaussian_shear_covariance`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.special import eval_legendre

from ..cosmology import theory

# Bridle & King (2007) NLA intrinsic-alignment normalisation C_1 * rho_crit
# @sc [decision:redshift_calibration.photometric_nz_method]
_C1_RHOCRIT = 0.0134


# ---------------------------------------------------------------------------
# 1. Self-Organising Maps (Euclidean and DES NoiseSOM asinh / fuzzy metrics)
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SOM:
    """Self-organising map stored as a JAX pytree.

    Attributes
    ----------
    code : (n_cells, n_features) array
        Cell prototype vectors (standardised features for Euclidean SOMs,
        positive template fluxes for asinh SOMs).
    shape : (ny, nx) tuple of ints
        2D grid dimensions; ``ny * nx == n_cells``.
    center : (n_features,) array
        Feature mean subtracted before Euclidean assignment (zeros if unstandardised).
    scale : (n_features,) array
        Feature standard deviation divided before Euclidean assignment (ones if unstandardised).
    metric : str
        ``"euclidean"`` or ``"asinh"``.
    wrap : bool
        Whether the 2D grid has toroidal (periodic) boundary conditions.
    """

    code: jax.Array
    shape: tuple[int, int]
    center: jax.Array
    scale: jax.Array
    metric: str = "euclidean"
    wrap: bool = False

    @property
    def n_cells(self) -> int:
        return int(self.shape[0] * self.shape[1])

    @property
    def n_features(self) -> int:
        return int(self.code.shape[-1])

    def tree_flatten(self):
        return (self.code, self.center, self.scale), (self.shape, self.metric, self.wrap)

    @classmethod
    def tree_unflatten(cls, aux, children):
        code, center, scale = children
        shape, metric, wrap = aux
        return cls(code=code, shape=shape, center=center, scale=scale, metric=metric, wrap=wrap)


def _scale_grid(
    ln_scale_sigma: float,
    ln_scale_step: float,
    max_sigma: float,
    dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Scale factors ``s``, ``ln_s`` and quadratic penalty ``(ln s / sigma)^2``."""
    if ln_scale_sigma > 0.0:
        n_s = int(math.ceil(max_sigma * ln_scale_sigma / ln_scale_step))
        ln_s = jnp.linspace(
            -max_sigma * ln_scale_sigma,
            max_sigma * ln_scale_sigma,
            n_s,
            dtype=dtype,
        )
        s = jnp.exp(ln_s)
        s_penalty = (ln_s / ln_scale_sigma) ** 2
    else:
        ln_s = jnp.zeros((1,), dtype=dtype)
        s = jnp.ones((1,), dtype=dtype)
        s_penalty = jnp.zeros((1,), dtype=dtype)
    return s, ln_s, s_penalty


def _gaussian_1d_matrix(n: int, sigma: float, wrap: bool, dtype) -> jax.Array:
    """1D Gaussian smoothing matrix matching ``scipy.ndimage.gaussian_filter``."""
    if sigma <= 0.0:
        return jnp.eye(n, dtype=dtype)
    idx = np.arange(n, dtype=np.int64)
    diff = idx[:, None] - idx[None, :]
    if wrap:
        half = n // 2
        d = ((diff + half) % n) - half
        w = np.exp(-0.5 * (d / sigma) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        return jnp.asarray(w, dtype=dtype)
    radius = int(4.0 * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    phi = np.exp(-0.5 * (offsets / sigma) ** 2)
    phi /= phi.sum()
    mat = np.zeros((n, n), dtype=np.float64)
    mask = np.abs(diff) <= radius
    mat[mask] = phi[diff[mask] + radius]
    return jnp.asarray(mat, dtype=dtype)


def _euclidean_dsq_block(code: jax.Array, x: jax.Array) -> jax.Array:
    """Squared Euclidean distances ``(B, C)`` via BLAS matrix multiply."""
    x_sq = jnp.sum(x * x, axis=-1, keepdims=True)
    c_sq = jnp.sum(code * code, axis=-1)[None, :]
    return jnp.maximum(x_sq + c_sq - 2.0 * (x @ code.T), 0.0)


def _asinh_dsq_block(
    cells: jax.Array,
    fluxes: jax.Array,
    errors: jax.Array,
    s: jax.Array,
    ln_s: jax.Array,
    s_penalty: jax.Array,
    *,
    marginalize_scale: bool = False,
    temperature: float = 1.0,
) -> jax.Array:
    """DES ``AsinhMetric`` distance squared ``(B, C)`` via low-memory scan over scales."""
    vf = fluxes / errors
    df = jnp.arcsinh(vf)
    # Clamp exponent argument at 10 (exp(20) >> 1000) so minimum has zero, finite gradient
    w = jnp.minimum(jnp.exp(2.0 * jnp.minimum(vf - 4.0, 10.0)), 1000.0)
    inv_1pw = 1.0 / (1.0 + w)
    h = jnp.sqrt(1.0 + vf * vf)

    inv_err = 1.0 / errors
    cells_t = cells.T  # (F, C): keep cell axis contiguous for CPU SIMD vectorisation
    vn = inv_err[:, :, None] * cells_t[None, :, :]  # (B, F, C)
    log_2_vn = jnp.log(2.0 * cells_t)[None, :, :] - jnp.log(errors)[:, :, None]
    w_b = w[:, :, None]
    inv_1pw_b = inv_1pw[:, :, None]
    df_b = df[:, :, None]
    h_b = h[:, :, None]

    def _one_scale(s_k, ln_s_k, pen_k):
        vn_s = s_k * vn
        dn = (jnp.arcsinh(vn_s) + w_b * (log_2_vn + ln_s_k)) * inv_1pw_b
        d = (dn - df_b) * h_b
        return jnp.sum(d * d, axis=1) + pen_k

    dsq0 = _one_scale(s[0], ln_s[0], s_penalty[0])
    if s.shape[0] == 1:
        return dsq0

    if not marginalize_scale:
        def _scan_min(best, elem):
            s_k, ln_s_k, pen_k = elem
            return jnp.minimum(best, _one_scale(s_k, ln_s_k, pen_k)), None

        dsq, _ = jax.lax.scan(_scan_min, dsq0, (s[1:], ln_s[1:], s_penalty[1:]))
        return dsq

    inv_2t = -0.5 / temperature

    def _scan_lse(acc, elem):
        s_k, ln_s_k, pen_k = elem
        return jnp.logaddexp(acc, inv_2t * _one_scale(s_k, ln_s_k, pen_k)), None

    lse, _ = jax.lax.scan(_scan_lse, inv_2t * dsq0, (s[1:], ln_s[1:], s_penalty[1:]))
    return (-2.0 * temperature) * lse


def asinh_distance_sq(
    cells: ArrayLike,
    fluxes: ArrayLike,
    errors: ArrayLike,
    *,
    min_error: float = 0.0,
    ln_scale_sigma: float = 0.4,
    ln_scale_step: float = 0.02,
    max_sigma: float = 3.0,
    marginalize_scale: bool = False,
    temperature: float = 1.0,
) -> jax.Array:
    """DES ``NoiseSOM.AsinhMetric`` distance squared between fluxes and cell templates.

    Implements Sánchez et al. (2020) Appendix A (Eqs. A2–A7). Transitions smoothly
    from linear flux distance at low S/N to logarithmic flux distance at high S/N,
    minimising (or marginalising when ``marginalize_scale=True``) over an overall
    flux scale factor ``s = exp(ln s)`` with Gaussian prior width ``ln_scale_sigma``.

    Parameters
    ----------
    cells : (n_cells, n_bands) array
        Positive template fluxes per SOM cell.
    fluxes, errors : (n_obj, n_bands) or (n_bands,) arrays
        Observed fluxes (may be negative) and positive flux uncertainties.
    min_error : float
        Fractional error floor ``ee = max(errors, |fluxes| * min_error)``.
    ln_scale_sigma, ln_scale_step, max_sigma : float
        Log-scale prior width, grid spacing, and half-range in units of ``ln_scale_sigma``.
        Set ``ln_scale_sigma <= 0`` for unit scale only.
    marginalize_scale : bool
        If False (default), takes ``min_s d^2(s)`` matching ``AsinhMetric``.
        If True, computes ``-2 * T * logsumexp(-d^2(s) / (2 T))`` so derivatives
        across scale-grid switches stay smooth.
    temperature : float
        Temperature ``T`` used when ``marginalize_scale=True``.

    Returns
    -------
    dsq : (n_obj, n_cells) or (n_cells,) array
    """
    cells = jnp.asarray(cells)
    fluxes = jnp.asarray(fluxes)
    errors = jnp.asarray(errors)
    dtype = jnp.result_type(cells, fluxes, errors)
    cells = cells.astype(dtype)
    fluxes = fluxes.astype(dtype)
    errors = errors.astype(dtype)

    single = fluxes.ndim == 1
    if single:
        fluxes = fluxes[None, :]
        errors = errors[None, :]

    ee = jnp.maximum(errors, jnp.abs(fluxes) * min_error) if min_error > 0.0 else errors
    s, ln_s, s_penalty = _scale_grid(ln_scale_sigma, ln_scale_step, max_sigma, dtype)
    dsq = _asinh_dsq_block(
        cells,
        fluxes,
        ee,
        s,
        ln_s,
        s_penalty,
        marginalize_scale=marginalize_scale,
        temperature=temperature,
    )
    return dsq[0] if single else dsq


def fuzzy_prob(
    cells: ArrayLike,
    fluxes: ArrayLike,
    errors: ArrayLike,
    *,
    min_error: float = 0.0,
    ln_scale_sigma: float = 0.4,
    ln_scale_step: float = 0.02,
    max_sigma: float = 3.0,
    max_scale: bool = False,
    normalize: bool = True,
) -> jax.Array:
    """Gaussian flux-space cell likelihood marginalised over flux scale (DES ``fuzzyProb``).

    Matches ``NoiseSOM.fuzzyProb`` (up to transpose: returns ``(n_obj, n_cells)``)
    and is differentiable with respect to ``fluxes``, ``errors``, and ``cells``.

    Parameters
    ----------
    cells : (n_cells, n_bands) array
        Positive template fluxes per SOM cell.
    fluxes, errors : (n_obj, n_bands) arrays
        Observed fluxes and positive flux uncertainties.
    min_error : float
        Fractional error floor applied to ``errors``.
    ln_scale_sigma, ln_scale_step, max_sigma : float
        Log-scale prior grid parameters.
    max_scale : bool
        If True, evaluate at the best-fit scale factor instead of marginalising.
    normalize : bool
        If True (default), normalise rows to sum to one over cells.
        If False, return unnormalised relative probabilities shifted by each
        object's minimum chi-squared, matching ``NoiseSOM.fuzzyProb.T``.
    """
    cells = jnp.asarray(cells)
    fluxes = jnp.asarray(fluxes)
    errors = jnp.asarray(errors)
    dtype = jnp.result_type(cells, fluxes, errors)
    cells = cells.astype(dtype)
    fluxes = fluxes.astype(dtype)
    errors = errors.astype(dtype)

    ee = jnp.maximum(errors, jnp.abs(fluxes) * min_error) if min_error > 0.0 else errors
    inv_var = 1.0 / (ee * ee)
    s, _, s_penalty = _scale_grid(ln_scale_sigma, ln_scale_step, max_sigma, dtype)

    snn = inv_var @ (cells * cells).T  # (B, C)
    snt = (fluxes * inv_var) @ cells.T  # (B, C)
    stt = jnp.sum(fluxes * fluxes * inv_var, axis=-1)  # (B,)

    chisq = (
        stt[:, None, None]
        - (2.0 * s[None, None, :]) * snt[:, :, None]
        + (s * s)[None, None, :] * snn[:, :, None]
        + s_penalty[None, None, :]
    )
    chisq0 = jnp.min(chisq, axis=(1, 2), keepdims=True)
    chisq = chisq - chisq0
    if max_scale:
        raw = jnp.exp(-0.5 * jnp.min(chisq, axis=-1))
    else:
        raw = jnp.sum(jnp.exp(-0.5 * chisq), axis=-1)
    if normalize:
        return raw / jnp.sum(raw, axis=-1, keepdims=True)
    return raw


@jax.jit
def _euclid_hard_chunk(code: jax.Array, x: jax.Array, center: jax.Array, scale: jax.Array):
    xs = (x - center) / scale
    dsq = _euclidean_dsq_block(code, xs)
    idx = jnp.argmin(dsq, axis=-1).astype(jnp.int32)
    best = jnp.take_along_axis(dsq, idx[:, None], axis=-1)[:, 0]
    return idx, best


@jax.jit
def _asinh_hard_chunk(
    code: jax.Array,
    fluxes: jax.Array,
    errors: jax.Array,
    s: jax.Array,
    ln_s: jax.Array,
    s_penalty: jax.Array,
    min_error: ArrayLike,
):
    ee = jnp.maximum(errors, jnp.abs(fluxes) * min_error)
    dsq = _asinh_dsq_block(code, fluxes, ee, s, ln_s, s_penalty, marginalize_scale=False)
    idx = jnp.argmin(dsq, axis=-1).astype(jnp.int32)
    best = jnp.take_along_axis(dsq, idx[:, None], axis=-1)[:, 0]
    return idx, best


def _is_traced(x) -> bool:
    return isinstance(x, jax.core.Tracer)


def _pad_chunk(arr, start: int, stop: int, batch_size: int, fill: float = 0.0):
    chunk = arr[start:stop]
    n = stop - start
    if n == batch_size:
        return jnp.asarray(chunk)
    pad = batch_size - n
    return jnp.pad(jnp.asarray(chunk), ((0, pad), (0, 0)), constant_values=fill)


def assign_som(
    som: SOM,
    features: jax.Array | np.ndarray,
    *,
    errors: jax.Array | np.ndarray | None = None,
    soft: bool = False,
    temperature: float = 1.0,
    min_error: float = 0.0,
    ln_scale_sigma: float = 0.4,
    ln_scale_step: float = 0.02,
    max_sigma: float = 3.0,
    batch_size: int | None = None,
) -> tuple[jax.Array, jax.Array] | jax.Array:
    """Assign objects to a SOM (hard BMU or soft differentiable probabilities).

    Parameters
    ----------
    som : SOM
        Trained (or externally constructed) map.
    features : (n_obj, n_features) array
        Feature vectors (or fluxes when ``som.metric == "asinh"``).
    errors : (n_obj, n_features) array, optional
        Flux uncertainties, required when ``som.metric == "asinh"``.
    soft : bool
        If False (default), return ``(cells, dsq)`` with hard BMU indices
        ``(n_obj,)`` int32 and minimum squared distances ``(n_obj,)``.
        If True, return ``probs`` of shape ``(n_obj, n_cells)`` summing to 1
        across cells, differentiable with respect to ``features`` and ``som.code``.
    temperature : float
        Softmax temperature ``T`` for soft assignment (``exp(-d^2 / (2 T))``).
    min_error, ln_scale_sigma, ln_scale_step, max_sigma : float
        Parameters for ``som.metric == "asinh"``.
    batch_size : int, optional
        Chunk size along the object axis for bounded-memory evaluation on large
        catalogues. Defaults to 16384 (Euclidean) or 256 (asinh) for concrete
        hard assignment.
    """
    code = som.code
    dtype = jnp.result_type(code.dtype, np.asarray(features).dtype if not _is_traced(features) else features.dtype)
    code_d = code.astype(dtype)

    if soft:
        x = jnp.asarray(features, dtype=dtype)
        if som.metric == "euclidean":
            xs = (x - som.center.astype(dtype)) / som.scale.astype(dtype)
            if batch_size is None or xs.shape[0] <= batch_size:
                dsq = _euclidean_dsq_block(code_d, xs)
                return jax.nn.softmax(-0.5 * dsq / temperature, axis=-1)
            # Chunked scan for bounded memory under jit/grad
            n = xs.shape[0]
            n_full = (n + batch_size - 1) // batch_size
            pad = n_full * batch_size - n
            xs_p = jnp.pad(xs, ((0, pad), (0, 0))) if pad else xs
            xs_b = xs_p.reshape(n_full, batch_size, -1)

            def _euclid_soft_step(_, xb):
                dsq = _euclidean_dsq_block(code_d, xb)
                return None, jax.nn.softmax(-0.5 * dsq / temperature, axis=-1)

            _, probs_b = jax.lax.scan(_euclid_soft_step, None, xs_b)
            return probs_b.reshape(n_full * batch_size, -1)[:n]

        if som.metric == "asinh":
            err = jnp.asarray(errors, dtype=dtype)
            ee = jnp.maximum(err, jnp.abs(x) * min_error) if min_error > 0.0 else err
            s, ln_s, s_penalty = _scale_grid(ln_scale_sigma, ln_scale_step, max_sigma, dtype)
            if batch_size is None or x.shape[0] <= batch_size:
                dsq = _asinh_dsq_block(
                    code_d, x, ee, s, ln_s, s_penalty,
                    marginalize_scale=True, temperature=temperature,
                )
                return jax.nn.softmax(-0.5 * dsq / temperature, axis=-1)
            n = x.shape[0]
            n_full = (n + batch_size - 1) // batch_size
            pad = n_full * batch_size - n
            x_p = jnp.pad(x, ((0, pad), (0, 0))) if pad else x
            e_p = jnp.pad(ee, ((0, pad), (0, 0)), constant_values=1.0) if pad else ee
            x_b = x_p.reshape(n_full, batch_size, -1)
            e_b = e_p.reshape(n_full, batch_size, -1)

            def _asinh_soft_step(_, pair):
                xb, eb = pair
                dsq = _asinh_dsq_block(
                    code_d, xb, eb, s, ln_s, s_penalty,
                    marginalize_scale=True, temperature=temperature,
                )
                return None, jax.nn.softmax(-0.5 * dsq / temperature, axis=-1)

            _, probs_b = jax.lax.scan(_asinh_soft_step, None, (x_b, e_b))
            return probs_b.reshape(n_full * batch_size, -1)[:n]

        raise ValueError(f"Unknown SOM metric {som.metric!r}")

    # Hard assignment path
    n = features.shape[0]
    traced = _is_traced(features) or _is_traced(code)

    if som.metric == "euclidean":
        center_d = som.center.astype(dtype)
        scale_d = som.scale.astype(dtype)
        if traced:
            return _euclid_hard_chunk(code_d, jnp.asarray(features, dtype=dtype), center_d, scale_d)
        bs = 16384 if batch_size is None else int(batch_size)
        if n <= bs:
            return _euclid_hard_chunk(code_d, jnp.asarray(features, dtype=dtype), center_d, scale_d)
        cells_out = np.empty(n, dtype=np.int32)
        dsq_out = np.empty(n, dtype=np.dtype(dtype))
        for start in range(0, n, bs):
            stop = min(start + bs, n)
            xb = _pad_chunk(features, start, stop, bs, fill=0.0).astype(dtype)
            c_b, d_b = _euclid_hard_chunk(code_d, xb, center_d, scale_d)
            m = stop - start
            cells_out[start:stop] = np.asarray(c_b[:m])
            dsq_out[start:stop] = np.asarray(d_b[:m])
        return jnp.asarray(cells_out), jnp.asarray(dsq_out)

    if som.metric == "asinh":
        s, ln_s, s_penalty = _scale_grid(ln_scale_sigma, ln_scale_step, max_sigma, dtype)
        if traced:
            return _asinh_hard_chunk(
                code_d,
                jnp.asarray(features, dtype=dtype),
                jnp.asarray(errors, dtype=dtype),
                s, ln_s, s_penalty, min_error,
            )
        bs = 256 if batch_size is None else int(batch_size)
        if n <= bs:
            return _asinh_hard_chunk(
                code_d,
                jnp.asarray(features, dtype=dtype),
                jnp.asarray(errors, dtype=dtype),
                s, ln_s, s_penalty, min_error,
            )
        cells_out = np.empty(n, dtype=np.int32)
        dsq_out = np.empty(n, dtype=np.dtype(dtype))
        for start in range(0, n, bs):
            stop = min(start + bs, n)
            xb = _pad_chunk(features, start, stop, bs, fill=0.0).astype(dtype)
            eb = _pad_chunk(errors, start, stop, bs, fill=1.0).astype(dtype)
            c_b, d_b = _asinh_hard_chunk(code_d, xb, eb, s, ln_s, s_penalty, min_error)
            m = stop - start
            cells_out[start:stop] = np.asarray(c_b[:m])
            dsq_out[start:stop] = np.asarray(d_b[:m])
        return jnp.asarray(cells_out), jnp.asarray(dsq_out)

    raise ValueError(f"Unknown SOM metric {som.metric!r}")


def soft_cell_weights(
    som: SOM,
    features: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    errors: ArrayLike | None = None,
    temperature: float = 1.0,
    min_error: float = 0.0,
    ln_scale_sigma: float = 0.4,
    ln_scale_step: float = 0.02,
    max_sigma: float = 3.0,
    use_fuzzy_prob: bool = False,
    batch_size: int = 2048,
) -> jax.Array:
    """Sum weighted soft SOM assignments per cell in bounded memory, differentiable.

    Computes ``sum_i weights[i] * p(c | features[i])`` without materialising the
    full ``(n_obj, n_cells)`` matrix. Differentiable with respect to ``features``,
    ``weights``, ``errors``, and ``som.code``.
    """
    x = jnp.asarray(features)
    dtype = jnp.result_type(som.code.dtype, x.dtype)
    x = x.astype(dtype)
    code_d = som.code.astype(dtype)
    w_obj = jnp.ones((x.shape[0],), dtype=dtype) if weights is None else jnp.asarray(weights, dtype=dtype)

    n = x.shape[0]
    bs = min(int(batch_size), n)
    n_blocks = (n + bs - 1) // bs
    pad = n_blocks * bs - n

    x_p = jnp.pad(x, ((0, pad), (0, 0))) if pad else x
    w_p = jnp.pad(w_obj, (0, pad)) if pad else w_obj
    x_b = x_p.reshape(n_blocks, bs, -1)
    w_b = w_p.reshape(n_blocks, bs)

    if som.metric == "euclidean" and not use_fuzzy_prob:
        center_d = som.center.astype(dtype)
        scale_d = som.scale.astype(dtype)

        @jax.checkpoint
        def _step(acc, pair):
            xb, wb = pair
            xs = (xb - center_d) / scale_d
            dsq = _euclidean_dsq_block(code_d, xs)
            probs = jax.nn.softmax(-0.5 * dsq / temperature, axis=-1)
            return acc + wb @ probs, None

        totals, _ = jax.lax.scan(_step, jnp.zeros((som.n_cells,), dtype=dtype), (x_b, w_b))
        return totals

    err = jnp.asarray(errors, dtype=dtype)
    e_p = jnp.pad(err, ((0, pad), (0, 0)), constant_values=1.0) if pad else err
    e_b = e_p.reshape(n_blocks, bs, -1)

    if use_fuzzy_prob:
        @jax.checkpoint
        def _step(acc, triple):
            xb, eb, wb = triple
            probs = fuzzy_prob(
                code_d, xb, eb,
                min_error=min_error,
                ln_scale_sigma=ln_scale_sigma,
                ln_scale_step=ln_scale_step,
                max_sigma=max_sigma,
                normalize=True,
            )
            return acc + wb @ probs, None

        totals, _ = jax.lax.scan(_step, jnp.zeros((som.n_cells,), dtype=dtype), (x_b, e_b, w_b))
        return totals

    s, ln_s, s_penalty = _scale_grid(ln_scale_sigma, ln_scale_step, max_sigma, dtype)

    @jax.checkpoint
    def _step(acc, triple):
        xb, eb, wb = triple
        ee = jnp.maximum(eb, jnp.abs(xb) * min_error) if min_error > 0.0 else eb
        dsq = _asinh_dsq_block(
            code_d, xb, ee, s, ln_s, s_penalty,
            marginalize_scale=True, temperature=temperature,
        )
        probs = jax.nn.softmax(-0.5 * dsq / temperature, axis=-1)
        return acc + wb @ probs, None

    totals, _ = jax.lax.scan(_step, jnp.zeros((som.n_cells,), dtype=dtype), (x_b, e_b, w_b))
    return totals


def _init_som_code(
    x: jax.Array,
    shape: tuple[int, int],
    init: str | jax.Array | np.ndarray,
    key: jax.Array | None,
    log_domain: bool,
    errors: jax.Array | None,
) -> jax.Array:
    ny, nx = shape
    n_cells = ny * nx
    dtype = x.dtype

    if not isinstance(init, str):
        arr = jnp.asarray(init, dtype=dtype).reshape(n_cells, x.shape[1])
        return arr

    work = jnp.log(jnp.maximum(x, errors)) if log_domain else x

    if init == "pca":
        work_c = work - jnp.mean(work, axis=0) if log_domain else work
        _, s, vt = jnp.linalg.svd(work_c, full_matrices=False)
        gx, gy = jnp.meshgrid(
            jnp.linspace(-2.0, 2.0, nx, dtype=dtype),
            jnp.linspace(-2.0, 2.0, ny, dtype=dtype),
        )
        grid = jnp.stack([gx, gy], axis=-1).reshape(-1, 2)
        code = grid @ (vt[:2] * s[:2, None] / math.sqrt(work.shape[0]))
        if log_domain:
            code = code + jnp.mean(work, axis=0)
        if key is not None:
            code = code + 0.001 * jax.random.normal(key, code.shape, dtype=dtype)
        return jnp.exp(code) if log_domain else code

    if init == "sample":
        idx = jax.random.choice(key, work.shape[0], shape=(n_cells,), replace=False)
        code = work[idx]
        return jnp.exp(code) if log_domain else code

    if init == "uniform":
        lo = jnp.min(work, axis=0)
        hi = jnp.max(work, axis=0)
        u = jax.random.uniform(key, (n_cells, work.shape[1]), dtype=dtype)
        code = lo + (hi - lo) * u
        return jnp.exp(code) if log_domain else code

    raise ValueError(f"Unknown init={init!r}; expected 'pca', 'sample', 'uniform', or an array.")


def train_som(
    features: jax.Array | np.ndarray,
    shape: tuple[int, int],
    *,
    metric: str = "euclidean",
    errors: jax.Array | np.ndarray | None = None,
    epochs: int = 60,
    sigma_init: float | None = None,
    sigma_final: float = 0.5,
    standardize: bool = True,
    wrap: bool = False,
    init: str | jax.Array | np.ndarray = "pca",
    key: jax.Array | None = None,
    min_error: float = 0.01,
    ln_scale_sigma: float = 0.4,
    ln_scale_step: float = 0.02,
    max_sigma: float = 3.0,
    batch_size: int | None = None,
) -> SOM:
    """Train a 2D batch self-organising map in JAX.

    For ``metric="euclidean"`` with ``wrap=False`` and ``init="pca"``, this matches
    ``sp_validation.nz.calibration.train``: PCA initialisation, geometric Gaussian
    neighbourhood decay, and batch cell updates smoothed on the 2D grid.

    For ``metric="asinh"``, assigns objects with DES's ``AsinhMetric`` (flux scale
    minimisation) and performs SNR-weighted batch updates in log-flux space so
    template fluxes stay strictly positive while negative/low-S/N bands do not bias
    the prototypes.

    Parameters
    ----------
    features : (n_train, n_features) array
        Training features (or fluxes for ``metric="asinh"``).
    shape : (ny, nx) tuple of ints
        2D SOM grid dimensions.
    metric : {"euclidean", "asinh"}
        Distance metric.
    errors : (n_train, n_features) array, optional
        Flux uncertainties, required for ``metric="asinh"``.
    epochs : int
        Number of batch training epochs.
    sigma_init, sigma_final : float
        Initial (default ``max(shape) / 5``) and final Gaussian smoothing radii.
    standardize : bool
        Standardise features to zero mean and unit variance for Euclidean SOMs.
    wrap : bool
        Toroidal (periodic) grid when True, planar when False.
    init : {"pca", "sample", "uniform"} or array
        Initialisation strategy, or explicit starting code array.
    key : jax.Array, optional
        PRNG key for random jitter (``"pca"``) or random initialisation.
    min_error, ln_scale_sigma, ln_scale_step, max_sigma : float
        Noise-aware metric parameters for ``metric="asinh"``.
    batch_size : int, optional
        Chunk size for BMU assignment within each epoch.
    """
    ny, nx = int(shape[0]), int(shape[1])
    n_cells = ny * nx
    x_raw = jnp.asarray(features)
    dtype = x_raw.dtype
    n_feat = x_raw.shape[1]

    sig0 = max(ny, nx) / 5.0 if sigma_init is None else float(sigma_init)
    sigmas = np.geomspace(sig0, float(sigma_final), int(epochs))

    if metric == "euclidean":
        if standardize:
            center = jnp.mean(x_raw, axis=0)
            scale = jnp.std(x_raw, axis=0)
            scale = jnp.where(scale == 0, jnp.ones_like(scale), scale)
            x = (x_raw - center) / scale
        else:
            center = jnp.zeros((n_feat,), dtype=dtype)
            scale = jnp.ones((n_feat,), dtype=dtype)
            x = x_raw

        code = _init_som_code(x, (ny, nx), init, key, log_domain=False, errors=None)
        zero_c = jnp.zeros((n_feat,), dtype=dtype)
        one_s = jnp.ones((n_feat,), dtype=dtype)

        @jax.jit
        def _euclid_update(code_cur, cells_idx, ky, kx):
            counts = jnp.zeros((n_cells,), dtype=dtype).at[cells_idx].add(1.0).reshape(ny, nx)
            sums = jnp.zeros((n_cells, n_feat), dtype=dtype).at[cells_idx].add(x).reshape(ny, nx, n_feat)
            den = (ky @ counts @ kx.T).reshape(n_cells)
            num = jnp.einsum("ay,bx,yxf->abf", ky, kx, sums).reshape(n_cells, n_feat)
            return jnp.where((den > 1e-15)[:, None], num / jnp.where(den > 1e-15, den, 1.0)[:, None], code_cur)

        for sigma in sigmas:
            tmp_som = SOM(code=code, shape=(ny, nx), center=zero_c, scale=one_s, metric="euclidean", wrap=wrap)
            cells_idx, _ = assign_som(tmp_som, x, batch_size=batch_size)
            ky = _gaussian_1d_matrix(ny, float(sigma), wrap, dtype)
            kx = _gaussian_1d_matrix(nx, float(sigma), wrap, dtype)
            code = _euclid_update(code, cells_idx, ky, kx)

        return SOM(code=code, shape=(ny, nx), center=center, scale=scale, metric="euclidean", wrap=wrap)

    if metric == "asinh":
        err_raw = jnp.asarray(errors, dtype=dtype)
        ee = jnp.maximum(err_raw, jnp.abs(x_raw) * min_error)
        code = _init_som_code(x_raw, (ny, nx), init, key, log_domain=True, errors=ee)

        vf_pos = jnp.maximum(x_raw / ee, 0.0)
        band_w = (vf_pos * vf_pos) / (1.0 + vf_pos * vf_pos)
        log_flux = jnp.log(jnp.maximum(x_raw, ee))
        wy = band_w * log_flux
        zero_c = jnp.zeros((n_feat,), dtype=dtype)
        one_s = jnp.ones((n_feat,), dtype=dtype)

        @jax.jit
        def _asinh_update(code_cur, cells_idx, ky, kx):
            w_sum = jnp.zeros((n_cells, n_feat), dtype=dtype).at[cells_idx].add(band_w).reshape(ny, nx, n_feat)
            wy_sum = jnp.zeros((n_cells, n_feat), dtype=dtype).at[cells_idx].add(wy).reshape(ny, nx, n_feat)
            den = jnp.einsum("ay,bx,yxf->abf", ky, kx, w_sum).reshape(n_cells, n_feat)
            num = jnp.einsum("ay,bx,yxf->abf", ky, kx, wy_sum).reshape(n_cells, n_feat)
            log_next = jnp.where(den > 1e-12, num / jnp.where(den > 1e-12, den, 1.0), jnp.log(code_cur))
            return jnp.exp(log_next)

        for sigma in sigmas:
            tmp_som = SOM(code=code, shape=(ny, nx), center=zero_c, scale=one_s, metric="asinh", wrap=wrap)
            cells_idx, _ = assign_som(
                tmp_som, x_raw, errors=ee, min_error=0.0,
                ln_scale_sigma=ln_scale_sigma, ln_scale_step=ln_scale_step,
                max_sigma=max_sigma, batch_size=batch_size,
            )
            ky = _gaussian_1d_matrix(ny, float(sigma), wrap, dtype)
            kx = _gaussian_1d_matrix(nx, float(sigma), wrap, dtype)
            code = _asinh_update(code, cells_idx, ky, kx)

        return SOM(code=code, shape=(ny, nx), center=zero_c, scale=one_s, metric="asinh", wrap=wrap)

    raise ValueError(f"Unknown metric={metric!r}; expected 'euclidean' or 'asinh'.")


# ---------------------------------------------------------------------------
# 2. Single-SOM Direct Calibration (KiDS / UNIONS method)
# ---------------------------------------------------------------------------


def group_som_cells(som_or_code: SOM | jax.Array | np.ndarray, n_groups: int, *, method: str = "ward") -> np.ndarray:
    """Hierarchically cluster SOM cell prototypes into zero-based group IDs."""
    code = np.asarray(som_or_code.code if isinstance(som_or_code, SOM) else som_or_code, dtype=np.float64)
    return fcluster(linkage(code, method=method), int(n_groups), criterion="maxclust").astype(np.int32) - 1


# @sc [decision:redshift_calibration.photometric_nz_method]
def gold_threshold(
    cal_z: jax.Array | np.ndarray,
    cal_photoz: jax.Array | np.ndarray,
    *,
    floor: float = 0.4,
    nmad_factor: float = 5.0,
) -> float:
    """Compute ``max(floor, nmad_factor * NMAD(cal_z - cal_photoz))``."""
    residual = np.asarray(cal_z, dtype=np.float64) - np.asarray(cal_photoz, dtype=np.float64)
    residual = residual[np.isfinite(residual)]
    nmad = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    return float(max(floor, nmad_factor * nmad))


def gold_selection(
    source_weight: jax.Array,
    source_photoz_sum: jax.Array,
    cal_weight: jax.Array,
    cal_z_sum: jax.Array,
    threshold: float,
) -> jax.Array:
    """Boolean gold mask keeping supported cells/groups whose spec-z and photo-z agree."""
    sw = jnp.asarray(source_weight)
    sp = jnp.asarray(source_photoz_sum)
    cw = jnp.asarray(cal_weight)
    cz = jnp.asarray(cal_z_sum)
    spec_mean = jnp.where(cw > 0, cz / jnp.where(cw > 0, cw, 1.0), 0.0)
    phot_mean = jnp.where(sw > 0, sp / jnp.where(sw > 0, sw, 1.0), 0.0)
    return (cw > 0) & ((sw == 0) | (jnp.abs(spec_mean - phot_mean) <= threshold))


def deposit_nz(z: ArrayLike, weights: ArrayLike, z_grid: ArrayLike) -> jax.Array:
    """Linearly deposit weighted redshifts onto ``z_grid``, conserving trapezoid mass and mean.

    Matches ``sp_validation.nz.calibration.deposit`` to machine precision and is
    differentiable with respect to ``weights``.
    """
    z = jnp.asarray(z)
    weights = jnp.asarray(weights)
    z_grid = jnp.asarray(z_grid)
    dtype = jnp.result_type(z, weights, z_grid)
    z = z.astype(dtype)
    weights = weights.astype(dtype)
    z_grid = z_grid.astype(dtype)

    n_grid = z_grid.shape[0]
    lo = jnp.clip(jnp.searchsorted(z_grid, z, side="right") - 1, 0, n_grid - 2)
    frac = (z - z_grid[lo]) / (z_grid[lo + 1] - z_grid[lo])
    mass = jnp.zeros((n_grid,), dtype=dtype)
    mass = mass.at[lo].add(weights * (1.0 - frac))
    mass = mass.at[lo + 1].add(weights * frac)
    quad = 0.5 * jnp.concatenate([
        z_grid[1:2] - z_grid[0:1],
        z_grid[2:] - z_grid[:-2],
        z_grid[-1:] - z_grid[-2:-1],
    ])
    return mass / quad


def direct_cell_weights(
    source_cells: jax.Array,
    cal_cells: jax.Array,
    n_cells: int,
    *,
    source_weights: jax.Array | None = None,
    cal_weights: jax.Array | None = None,
    mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-cell weight ratios ``S_g / C_g`` and per-calibrator weights.

    Returns
    -------
    cell_ratios : (n_cells,) array
        ``S_g / C_g`` in masked, calibrator-supported cells; zero elsewhere.
    cal_out_weights : (n_cal,) array
        ``cell_ratios[cal_cells] * cal_weights``.
    """
    sc = jnp.asarray(source_cells, dtype=jnp.int32)
    cc = jnp.asarray(cal_cells, dtype=jnp.int32)
    sw = jnp.ones((sc.shape[0],), dtype=jnp.float64) if source_weights is None else jnp.asarray(source_weights)
    dtype = sw.dtype
    cw = jnp.ones((cc.shape[0],), dtype=dtype) if cal_weights is None else jnp.asarray(cal_weights, dtype=dtype)

    src_tot = jnp.zeros((n_cells,), dtype=dtype).at[sc].add(sw)
    cal_tot = jnp.zeros((n_cells,), dtype=dtype).at[cc].add(cw)
    keep = (cal_tot > 0) if mask is None else (jnp.asarray(mask, dtype=bool) & (cal_tot > 0))
    ratios = jnp.where(keep, src_tot / jnp.where(keep, cal_tot, 1.0), 0.0)
    return ratios, ratios[cc] * cw


def direct_nz_from_group_weights(
    source_group_weights: jax.Array,
    cal_z: jax.Array,
    cal_groups: jax.Array,
    z_grid: jax.Array,
    *,
    cal_bins: jax.Array | None = None,
    cal_weights: jax.Array | None = None,
    gold: jax.Array | None = None,
) -> jax.Array:
    """Differentiable direct-calibration ``n(z)`` from per-(bin, group) source weights.

    Takes ``source_group_weights`` of shape ``(n_bins, n_groups)`` (for example,
    from ``soft_cell_weights`` summed into groups) and returns unit-integral
    ``(n_bins, n_z)`` densities, differentiable with respect to ``source_group_weights``.
    """
    sgw = jnp.asarray(source_group_weights)
    dtype = sgw.dtype
    n_bins, n_groups = sgw.shape
    cz = jnp.asarray(cal_z, dtype=dtype)
    cg = jnp.asarray(cal_groups, dtype=jnp.int32)
    cw_in = jnp.ones((cz.shape[0],), dtype=dtype) if cal_weights is None else jnp.asarray(cal_weights, dtype=dtype)
    zg = jnp.asarray(z_grid, dtype=dtype)

    hists = []
    for k in range(n_bins):
        in_bin = jnp.ones((cz.shape[0],), dtype=bool) if cal_bins is None else (jnp.asarray(cal_bins) == k)
        cw_k = jnp.where(in_bin, cw_in, 0.0)
        cal_tot = jnp.zeros((n_groups,), dtype=dtype).at[cg].add(cw_k)
        keep = (cal_tot > 0) if gold is None else (jnp.asarray(gold[k], dtype=bool) & (cal_tot > 0))
        ratio = jnp.where(keep, sgw[k] / jnp.where(keep, cal_tot, 1.0), 0.0)
        w_cal = ratio[cg] * cw_k
        norm = jnp.sum(w_cal)
        hists.append(deposit_nz(cz, w_cal / jnp.where(norm > 0, norm, 1.0), zg))
    return jnp.stack(hists, axis=0)


class DirectCalibrationResult(NamedTuple):
    nz: jax.Array
    cal_weights: jax.Array
    gold: jax.Array
    cell_ratios: jax.Array
    gold_fraction: jax.Array
    mean_z: jax.Array


def direct_calibrate(
    source_groups: ArrayLike,
    source_bins: ArrayLike,
    source_weights: ArrayLike,
    cal_z: ArrayLike,
    cal_groups: ArrayLike,
    n_bins: int,
    n_groups: int,
    z_grid: ArrayLike,
    *,
    source_photoz: ArrayLike | None = None,
    cal_bins: ArrayLike | None = None,
    cal_weights: ArrayLike | None = None,
    cal_photoz: ArrayLike | None = None,
    gold: ArrayLike | None = None,
    threshold: float | None = None,
    floor: float = 0.4,
    nmad_factor: float = 5.0,
) -> DirectCalibrationResult:
    """Single-SOM direct calibration across tomographic bins (KiDS / UNIONS method).

    Matches ``sp_validation.nz.calibration.calibrate`` when given the same group
    assignments, bin IDs, and gold threshold.
    """
    sg = jnp.asarray(source_groups, dtype=jnp.int32)
    sb = jnp.asarray(source_bins, dtype=jnp.int32)
    sw = jnp.asarray(source_weights)
    dtype = sw.dtype
    cz = jnp.asarray(cal_z, dtype=dtype)
    cg = jnp.asarray(cal_groups, dtype=jnp.int32)
    cw_in = jnp.ones((cz.shape[0],), dtype=dtype) if cal_weights is None else jnp.asarray(cal_weights, dtype=dtype)
    zg = jnp.asarray(z_grid, dtype=dtype)

    if gold is None and source_photoz is not None:
        sp = jnp.asarray(source_photoz, dtype=dtype)
        if threshold is None:
            threshold = gold_threshold(cz, cal_photoz, floor=floor, nmad_factor=nmad_factor)
    else:
        sp = None

    hists, cws, masks, ratios, gold_fracs, means = [], [], [], [], [], []
    for k in range(n_bins):
        s_in = sb == k
        sw_k = jnp.where(s_in, sw, 0.0)
        sg_safe = jnp.where(s_in, sg, 0)
        src_tot = jnp.zeros((n_groups,), dtype=dtype).at[sg_safe].add(sw_k)

        c_in = jnp.ones((cz.shape[0],), dtype=bool) if cal_bins is None else (jnp.asarray(cal_bins) == k)
        cw_k = jnp.where(c_in, cw_in, 0.0)
        cg_safe = jnp.where(c_in, cg, 0)
        cal_tot = jnp.zeros((n_groups,), dtype=dtype).at[cg_safe].add(cw_k)

        if gold is None and sp is not None:
            psum = jnp.zeros((n_groups,), dtype=dtype).at[sg_safe].add(sw_k * sp)
            zsum = jnp.zeros((n_groups,), dtype=dtype).at[cg_safe].add(cw_k * cz)
            mask = gold_selection(src_tot, psum, cal_tot, zsum, threshold)
        elif gold is not None:
            mask = jnp.asarray(gold[k], dtype=bool) & (cal_tot > 0)
        else:
            mask = cal_tot > 0

        ratio = jnp.where(mask, src_tot / jnp.where(mask, cal_tot, 1.0), 0.0)
        w_cal = ratio[cg_safe] * cw_k
        norm = jnp.sum(w_cal)
        pre_gold = jnp.sum(sw_k)

        hists.append(deposit_nz(cz, w_cal / jnp.where(norm > 0, norm, 1.0), zg))
        cws.append(w_cal)
        masks.append(mask)
        ratios.append(ratio)
        gold_fracs.append(norm / jnp.where(pre_gold > 0, pre_gold, 1.0))
        means.append(jnp.sum(cz * w_cal) / jnp.where(norm > 0, norm, 1.0))

    return DirectCalibrationResult(
        nz=jnp.stack(hists, axis=0),
        cal_weights=jnp.stack(cws, axis=0),
        gold=jnp.stack(masks, axis=0),
        cell_ratios=jnp.stack(ratios, axis=0),
        gold_fraction=jnp.stack(gold_fracs, axis=0),
        mean_z=jnp.stack(means, axis=0),
    )


# ---------------------------------------------------------------------------
# 3. Two-SOM Calibration (DES SOMPZ / Euclid) and Three-Step Dirichlet (3sDir)
# ---------------------------------------------------------------------------


def transfer_matrix(
    deep_cells: ArrayLike,
    wide_cells: ArrayLike,
    n_deep: int,
    n_wide: int,
    *,
    weights: ArrayLike | None = None,
    normalize: str = "wide",
) -> jax.Array:
    """Deep-to-wide transfer matrix from paired objects (hard indices or soft probs).

    Parameters
    ----------
    deep_cells : (n_pair,) int or (n_pair, n_deep) float
        Deep SOM cell indices or soft assignment probabilities.
    wide_cells : (n_pair,) int or (n_pair, n_wide) float
        Wide SOM cell indices or soft assignment probabilities.
    n_deep, n_wide : int
        Number of deep and wide SOM cells.
    weights : (n_pair,) array, optional
        Per-object weights (e.g. shear response * shear weight / injection count).
    normalize : {"wide", "deep", "none"}
        ``"wide"`` (default, DES SOMPZ): column-normalised ``p(c | c_hat)``.
        ``"deep"``: row-normalised ``p(c_hat | c)``.
        ``"none"``: raw weighted counts ``M_{c, c_hat}`` (Euclid ``CosmoPipe``).

    Returns
    -------
    mat : (n_deep, n_wide) array
    """
    dc = jnp.asarray(deep_cells)
    wc = jnp.asarray(wide_cells)
    n_pair = dc.shape[0]
    w = jnp.ones((n_pair,), dtype=jnp.float64) if weights is None else jnp.asarray(weights)
    dtype = w.dtype

    if dc.ndim == 1 and wc.ndim == 1:
        mat = jnp.zeros((n_deep, n_wide), dtype=dtype).at[dc.astype(jnp.int32), wc.astype(jnp.int32)].add(w)
    else:
        p_d = jax.nn.one_hot(dc, n_deep, dtype=dtype) if dc.ndim == 1 else dc.astype(dtype)
        p_w = jax.nn.one_hot(wc, n_wide, dtype=dtype) if wc.ndim == 1 else wc.astype(dtype)
        mat = (p_d * w[:, None]).T @ p_w

    if normalize == "none":
        return mat
    if normalize == "wide":
        denom = jnp.sum(mat, axis=0, keepdims=True)
        return jnp.where(denom > 0, mat / jnp.where(denom > 0, denom, 1.0), 0.0)
    if normalize == "deep":
        denom = jnp.sum(mat, axis=1, keepdims=True)
        return jnp.where(denom > 0, mat / jnp.where(denom > 0, denom, 1.0), 0.0)
    raise ValueError(f"Unknown normalize={normalize!r}; expected 'wide', 'deep', or 'none'.")


def deep_cell_nz(
    deep_z: ArrayLike | None,
    deep_cells: ArrayLike,
    n_deep: int,
    *,
    z_grid: ArrayLike | None = None,
    z_edges: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    full_pz: ArrayLike | None = None,
) -> jax.Array:
    """Build per-deep-cell redshift distributions ``p(z | c)`` of shape ``(n_deep, n_z)``.

    Supply either ``z_grid`` (linear moment-conserving deposition, unit trapezoid integral)
    or ``z_edges`` (histogram bins, unit ``sum(h * dz)`` integral matching ``sompz_y6``).
    Supply either point redshifts ``deep_z`` or per-object PDFs ``full_pz`` ``(n_obj, n_z)``.
    Empty deep cells have all zeros.
    """
    dc = jnp.asarray(deep_cells, dtype=jnp.int32)
    n_obj = dc.shape[0]
    if full_pz is not None:
        pz = jnp.asarray(full_pz)
        dtype = pz.dtype
        w = jnp.ones((n_obj,), dtype=dtype) if weights is None else jnp.asarray(weights, dtype=dtype)
        if z_edges is not None:
            dz = jnp.diff(jnp.asarray(z_edges, dtype=dtype))
            obj_area = jnp.sum(pz * dz[None, :], axis=-1, keepdims=True)
            pz_norm = pz / jnp.where(obj_area > 0, obj_area, 1.0)
            cell_sum = jnp.zeros((n_deep, pz.shape[1]), dtype=dtype).at[dc].add(pz_norm * w[:, None])
            cell_area = jnp.sum(cell_sum * dz[None, :], axis=-1, keepdims=True)
            return jnp.where(cell_area > 0, cell_sum / jnp.where(cell_area > 0, cell_area, 1.0), 0.0)
        zg = jnp.asarray(z_grid, dtype=dtype)
        obj_area = jnp.trapezoid(pz, zg, axis=-1)[:, None]
        pz_norm = pz / jnp.where(obj_area > 0, obj_area, 1.0)
        cell_sum = jnp.zeros((n_deep, pz.shape[1]), dtype=dtype).at[dc].add(pz_norm * w[:, None])
        cell_area = jnp.trapezoid(cell_sum, zg, axis=-1)[:, None]
        return jnp.where(cell_area > 0, cell_sum / jnp.where(cell_area > 0, cell_area, 1.0), 0.0)

    z = jnp.asarray(deep_z)
    dtype = z.dtype
    w = jnp.ones((n_obj,), dtype=dtype) if weights is None else jnp.asarray(weights, dtype=dtype)

    if z_edges is not None:
        edges = jnp.asarray(z_edges, dtype=dtype)
        n_z = edges.shape[0] - 1
        dz = jnp.diff(edges)
        in_range = (z >= edges[0]) & (z <= edges[-1])
        # Match numpy.histogram: [e_k, e_{k+1}) except last bin [e_{-2}, e_{-1}]
        z_bin = jnp.clip(jnp.searchsorted(edges, z, side="right") - 1, 0, n_z - 1)
        counts = jnp.zeros((n_deep, n_z), dtype=dtype).at[dc, z_bin].add(jnp.where(in_range, w, 0.0))
        tot = jnp.sum(counts, axis=-1, keepdims=True)
        return jnp.where(tot > 0, counts / (jnp.where(tot > 0, tot, 1.0) * dz[None, :]), 0.0)

    zg = jnp.asarray(z_grid, dtype=dtype)
    n_z = zg.shape[0]
    lo = jnp.clip(jnp.searchsorted(zg, z, side="right") - 1, 0, n_z - 2)
    frac = (z - zg[lo]) / (zg[lo + 1] - zg[lo])
    mass = jnp.zeros((n_deep, n_z), dtype=dtype)
    mass = mass.at[dc, lo].add(w * (1.0 - frac))
    mass = mass.at[dc, lo + 1].add(w * frac)
    quad = 0.5 * jnp.concatenate([
        zg[1:2] - zg[0:1],
        zg[2:] - zg[:-2],
        zg[-1:] - zg[-2:-1],
    ])
    dens = mass / quad[None, :]
    tot = jnp.sum(mass, axis=-1, keepdims=True)
    return jnp.where(tot > 0, dens / jnp.where(tot > 0, tot, 1.0), 0.0)


def twosom_nz(
    wide_cell_weights: ArrayLike,
    pcchat: ArrayLike,
    deep_nz: ArrayLike,
    *,
    z_grid: ArrayLike | None = None,
    z_edges: ArrayLike | None = None,
) -> jax.Array:
    """Tomographic ``n(z)`` from wide-cell weights, transfer matrix ``p(c|c_hat)``, and ``p(z|c)``.

    Evaluates ``p(z | b) ∝ sum_{c, c_hat} p(z | c[, b]) p(c | c_hat) p(c_hat | b)``
    and normalises each bin to unit integral.

    Parameters
    ----------
    wide_cell_weights : (n_bins, n_wide) or (n_wide,) array
        Wide SOM cell weights ``p(c_hat | b)`` (need not be pre-normalised).
    pcchat : (n_deep, n_wide) array
        Column-normalised transfer matrix ``p(c | c_hat)``.
    deep_nz : (n_deep, n_z) or (n_bins, n_deep, n_z) array
        Deep cell redshift distributions ``p(z | c)``, or bin-conditioned ``p(z | c, b)``.
    z_grid : (n_z,) array, optional
        Redshift grid for trapezoid normalisation.
    z_edges : (n_z + 1,) array, optional
        Histogram bin edges for ``sum(h * dz)`` normalisation.
    """
    wcw = jnp.asarray(wide_cell_weights)
    pcchat = jnp.asarray(pcchat)
    deep_nz = jnp.asarray(deep_nz)
    dtype = jnp.result_type(wcw, pcchat, deep_nz)
    wcw = wcw.astype(dtype)
    pcchat = pcchat.astype(dtype)
    deep_nz = deep_nz.astype(dtype)

    single = wcw.ndim == 1
    if single:
        wcw = wcw[None, :]

    p_c_given_b = wcw @ pcchat.T  # (n_bins, n_deep)
    if deep_nz.ndim == 2:
        raw = p_c_given_b @ deep_nz  # (n_bins, n_z)
    else:
        raw = jnp.einsum("bc,bcz->bz", p_c_given_b, deep_nz)

    if z_edges is not None:
        dz = jnp.diff(jnp.asarray(z_edges, dtype=dtype))
        norm = jnp.sum(raw * dz[None, :], axis=-1, keepdims=True)
    elif z_grid is not None:
        norm = jnp.trapezoid(raw, jnp.asarray(z_grid, dtype=dtype), axis=-1)[:, None]
    else:
        norm = jnp.sum(raw, axis=-1, keepdims=True)

    nz = jnp.where(norm > 0, raw / jnp.where(norm > 0, norm, 1.0), 0.0)
    return nz[0] if single else nz


class TwoSOMResult(NamedTuple):
    nz: jax.Array
    pcchat: jax.Array
    p_c_given_b: jax.Array
    deep_nz: jax.Array
    wide_cell_weights: jax.Array


def twosom_calibrate(
    wide_cells: ArrayLike,
    wide_bins: ArrayLike,
    pair_deep_cells: ArrayLike,
    pair_wide_cells: ArrayLike,
    deep_cells: ArrayLike,
    deep_z: ArrayLike | None,
    n_deep: int,
    n_wide: int,
    n_bins: int,
    *,
    wide_weights: ArrayLike | None = None,
    pair_weights: ArrayLike | None = None,
    deep_weights: ArrayLike | None = None,
    deep_full_pz: ArrayLike | None = None,
    deep_wide_bins: ArrayLike | None = None,
    z_grid: ArrayLike | None = None,
    z_edges: ArrayLike | None = None,
) -> TwoSOMResult:
    """End-to-end two-SOM tomographic calibration (DES SOMPZ / Euclid).

    Parameters
    ----------
    wide_cells, wide_bins : (n_wide_obj,) int arrays
        Wide SOM cell and 0-based tomographic bin (``< 0`` excluded) per wide galaxy.
    pair_deep_cells, pair_wide_cells : (n_pair,) int arrays
        Deep and wide SOM cells of paired deep-to-wide objects (e.g. Balrog).
    deep_cells : (n_deep_obj,) int array
        Deep SOM cell of each redshift-sample galaxy.
    deep_z : (n_deep_obj,) array or None
        Redshifts of deep calibrators (omit if passing ``deep_full_pz``).
    n_deep, n_wide, n_bins : int
        Deep SOM cell count, wide SOM cell count, and tomographic bin count.
    wide_weights, pair_weights, deep_weights : arrays, optional
        Per-object weights for wide galaxies, paired injections, and deep calibrators.
    deep_full_pz : (n_deep_obj, n_z) array, optional
        Full per-object ``p(z)`` distributions instead of point redshifts ``deep_z``.
    deep_wide_bins : (n_deep_obj,) int array, optional
        If provided, enables bin-conditioned ``p(z | c, b)``: uses deep galaxies
        assigned to bin ``b`` in cells where they exist, falling back to unconditioned
        ``p(z | c)`` elsewhere.
    z_grid, z_edges : array, optional
        Redshift grid (deposition) or bin edges (histogram).
    """
    wc = jnp.asarray(wide_cells, dtype=jnp.int32)
    wb = jnp.asarray(wide_bins, dtype=jnp.int32)
    ww = jnp.ones((wc.shape[0],), dtype=jnp.float64) if wide_weights is None else jnp.asarray(wide_weights)
    dtype = ww.dtype

    wcw = jnp.zeros((n_bins, n_wide), dtype=dtype)
    valid = (wb >= 0) & (wb < n_bins)
    wcw = wcw.at[jnp.where(valid, wb, 0), wc].add(jnp.where(valid, ww, 0.0))
    row_sum = jnp.sum(wcw, axis=-1, keepdims=True)
    wcw = jnp.where(row_sum > 0, wcw / jnp.where(row_sum > 0, row_sum, 1.0), 0.0)

    pcchat = transfer_matrix(pair_deep_cells, pair_wide_cells, n_deep, n_wide, weights=pair_weights, normalize="wide")
    base_deep_nz = deep_cell_nz(
        deep_z, deep_cells, n_deep,
        z_grid=z_grid, z_edges=z_edges, weights=deep_weights, full_pz=deep_full_pz,
    )

    if deep_wide_bins is not None:
        dwb = jnp.asarray(deep_wide_bins, dtype=jnp.int32)
        dw = jnp.ones((len(deep_cells),), dtype=dtype) if deep_weights is None else jnp.asarray(deep_weights, dtype=dtype)
        per_bin = []
        for b in range(n_bins):
            w_b = jnp.where(dwb == b, dw, 0.0)
            h_b = deep_cell_nz(
                deep_z, deep_cells, n_deep,
                z_grid=z_grid, z_edges=z_edges, weights=w_b, full_pz=deep_full_pz,
            )
            has_b = jnp.sum(h_b, axis=-1, keepdims=True) > 0
            per_bin.append(jnp.where(has_b, h_b, base_deep_nz))
        dnz = jnp.stack(per_bin, axis=0)
    else:
        dnz = base_deep_nz

    p_c_given_b = wcw @ pcchat.T
    nz = twosom_nz(wcw, pcchat, dnz, z_grid=z_grid, z_edges=z_edges)
    return TwoSOMResult(nz=nz, pcchat=pcchat, p_c_given_b=p_c_given_b, deep_nz=dnz, wide_cell_weights=wcw)


def build_superphenotypes(
    counts_cz: jax.Array | np.ndarray,
    z_centers: jax.Array | np.ndarray,
    n_super: int,
) -> np.ndarray:
    """Group deep phenotype cells into ``n_super`` superphenotypes ordered by mean redshift.

    Follows Sánchez et al. (2020) Section 2.2: each populated cell is ranked by its
    mean redshift and partitioned into ``n_super`` equal-count superphenotypes so that
    superphenotypes are nearly disjoint in redshift. Empty cells are assigned to bin 0.
    """
    m = np.asarray(counts_cz, dtype=np.float64)
    zc = np.asarray(z_centers, dtype=np.float64)
    cell_tot = m.sum(axis=1)
    pop = cell_tot > 0
    mean_z = np.zeros(len(cell_tot), dtype=np.float64)
    mean_z[pop] = (m[pop] @ zc) / cell_tot[pop]

    super_id = np.zeros(len(cell_tot), dtype=np.int32)
    pop_idx = np.flatnonzero(pop)
    order = pop_idx[np.argsort(mean_z[pop_idx])]
    # Partition populated cells into n_super roughly equal-mass (by cell count) groups
    chunks = np.array_split(order, int(n_super))
    for t, idx in enumerate(chunks):
        super_id[idx] = t
    return super_id


def superphenotype_overlap(
    counts_cz: jax.Array | np.ndarray,
    superphenotypes: jax.Array | np.ndarray,
) -> float:
    """Redshift disjointness metric ``det(O^z)^(N_T / N_z)`` (Sánchez+2020 Eq. 5)."""
    m = np.asarray(counts_cz, dtype=np.float64)
    sup = np.asarray(superphenotypes, dtype=np.int32)
    n_t = int(sup.max()) + 1
    n_z = m.shape[1]
    m_tz = np.zeros((n_t, n_z), dtype=np.float64)
    np.add.at(m_tz, sup, m)
    norms = np.linalg.norm(m_tz, axis=1, keepdims=True)
    p = np.divide(m_tz, norms, out=np.zeros_like(m_tz), where=norms > 0)
    o_mat = p @ p.T
    det = max(float(np.linalg.det(o_mat)), 0.0)
    return float(det ** (n_t / n_z))


def sample_variance_lambda(
    cosmo: theory.Cosmology,
    z_edges: jax.Array | np.ndarray,
    area_deg2: float,
    counts_z: jax.Array | np.ndarray,
    *,
    bias: float | jax.Array = 1.0,
    lmax: int = 2000,
    pk_fn: Callable | None = None,
    matter_type: str = "cb",
) -> tuple[jax.Array, jax.Array]:
    """Theoretical sample variance ``SV(z)`` and inflation factor ``lambda_z = 1 + N_z SV(z)``.

    Implements Sánchez et al. (2020) Eqs. (2), (8)–(9) for a circular calibration
    patch of area ``area_deg2`` using ``narcissus.cosmology.theory`` thin-shell spectra.

    Returns
    -------
    lambda_z : (n_z,) array
        Ratio ``(shot + sample variance) / shot variance`` per redshift bin.
    sv_z : (n_z,) array
        Dimensionless angular density variance ``Var(Delta_z)`` per redshift bin.
    """
    edges = np.asarray(z_edges, dtype=np.float64)
    n_z = len(edges) - 1
    shells = []
    for k in range(n_z):
        za = np.linspace(edges[k], edges[k + 1], 17)
        wa = np.ones_like(za)
        shells.append(theory.RadialWindow(za=za, wa=wa, zeff=0.5 * (edges[k] + edges[k + 1])))

    if pk_fn is not None:
        cls = theory.shell_cls_from_pk(cosmo, shells, lmax=lmax, pk_fn=pk_fn, bias=bias)
    else:
        cls = theory.shell_cls(cosmo, shells, lmax=lmax, bias=bias, matter_type=matter_type)

    area_sr = float(area_deg2) * (math.pi / 180.0) ** 2
    cos_theta = 1.0 - area_sr / (2.0 * math.pi)
    ell = np.arange(lmax + 1, dtype=np.float64)
    f_ell = np.ones(lmax + 1, dtype=np.float64)
    p_minus = eval_legendre(ell[1:] - 1, cos_theta)
    p_plus = eval_legendre(ell[1:] + 1, cos_theta)
    f_ell[1:] = (2.0 * math.pi / area_sr) * (p_minus - p_plus) / (2.0 * ell[1:] + 1.0)

    weights_ell = jnp.asarray((2.0 * ell + 1.0) / (4.0 * math.pi) * (f_ell * f_ell), dtype=cls.dtype)
    auto_cls = jnp.diagonal(cls, axis1=0, axis2=1).T  # (n_z, lmax + 1)
    sv_z = auto_cls @ weights_ell
    nz_counts = jnp.asarray(counts_z, dtype=cls.dtype)
    lambda_z = 1.0 + nz_counts * sv_z
    return lambda_z, sv_z


def _dirichlet_safe(key: jax.Array, alpha: jax.Array, n_draws: int) -> jax.Array:
    """Draw ``(n_draws, *alpha.shape)`` Dirichlet samples, handling zero concentrations cleanly."""
    alpha = jnp.asarray(alpha)
    dtype = alpha.dtype
    pos = alpha > 0
    safe_alpha = jnp.where(pos, alpha, jnp.ones_like(alpha))
    g = jax.random.gamma(key, safe_alpha, shape=(n_draws,) + alpha.shape, dtype=dtype)
    g = jnp.where(pos[None, ...], g, 0.0)
    tot = jnp.sum(g, axis=-1, keepdims=True)
    return jnp.where(tot > 0, g / jnp.where(tot > 0, tot, 1.0), 0.0)


def _sample_3sdir_core(
    m_t_step1: jax.Array,
    m_tz: jax.Array,
    lam_bar: jax.Array,
    lam_t: jax.Array,
    m_cz: jax.Array,
    nz_c: np.ndarray | None,
    nz_z: np.ndarray | None,
    key: jax.Array,
    n_draws: int,
) -> jax.Array:
    k1, k2, k3 = jax.random.split(key, 3)
    dtype = m_cz.dtype
    n_deep, n_z = m_cz.shape

    # Step 1: f_T ~ Dir(M_T / bar(lambda)) -> (n_draws, n_T)
    f_t = _dirichlet_safe(k1, m_t_step1 / lam_bar, n_draws)

    # Step 2: f_{z|T} ~ Dir(M_{Tz} / lambda_T) -> (n_draws, n_T, n_z), f_z = sum_T f_T f_{z|T}
    f_z_given_t = _dirichlet_safe(k2, m_tz / lam_t[:, None], n_draws)
    f_z = jnp.einsum("dt,dtz->dz", f_t, f_z_given_t)

    # Step 3: f_{c|z} ~ Dir(M_{cz}) with NO sample-variance inflation
    if nz_c is not None and nz_z is not None:
        alpha_nz = m_cz[nz_c, nz_z]
        g_nz = jax.random.gamma(k3, alpha_nz, shape=(n_draws, alpha_nz.shape[0]), dtype=dtype)
        z_tot = jnp.zeros((n_draws, n_z), dtype=dtype).at[:, nz_z].add(g_nz)
        p_nz = g_nz / jnp.where(z_tot[:, nz_z] > 0, z_tot[:, nz_z], 1.0)
        return jnp.zeros((n_draws, n_deep, n_z), dtype=dtype).at[:, nz_c, nz_z].set(f_z[:, nz_z] * p_nz)

    f_c_given_z = _dirichlet_safe(k3, m_cz.T, n_draws)
    return f_z[:, None, :] * jnp.swapaxes(f_c_given_z, 1, 2)


def _prepare_3sdir_inputs(
    counts_cz: ArrayLike,
    superphenotypes: ArrayLike,
    lambda_z: ArrayLike,
    deep_counts_T: ArrayLike | None,
    lambda_bar: float | None,
):
    m_cz = jnp.asarray(counts_cz)
    dtype = m_cz.dtype
    sup = jnp.asarray(superphenotypes, dtype=jnp.int32)
    lam_z = jnp.asarray(lambda_z, dtype=dtype)
    n_t = int(np.max(np.asarray(sup))) + 1
    n_z = m_cz.shape[1]

    m_tz = jnp.zeros((n_t, n_z), dtype=dtype).at[sup].add(m_cz)
    m_t_z = jnp.sum(m_tz, axis=1)
    m_t_step1 = m_t_z if deep_counts_T is None else jnp.asarray(deep_counts_T, dtype=dtype)

    m_z = jnp.sum(m_cz, axis=0)
    lam_bar_j = (
        jnp.sum(lam_z * m_z) / jnp.where(jnp.sum(m_z) > 0, jnp.sum(m_z), 1.0)
        if lambda_bar is None
        else jnp.asarray(lambda_bar, dtype=dtype)
    )
    lam_t = jnp.where(
        m_t_z > 0,
        (m_tz @ lam_z) / jnp.where(m_t_z > 0, m_t_z, 1.0),
        1.0,
    )

    nz_c = nz_z = None
    if not _is_traced(counts_cz):
        m_np = np.asarray(m_cz)
        c_idx, z_idx = np.nonzero(m_np > 0)
        if 0 < len(c_idx) < 0.6 * m_np.size:
            nz_c, nz_z = c_idx.astype(np.int32), z_idx.astype(np.int32)

    return m_t_step1, m_tz, lam_bar_j, lam_t, m_cz, nz_c, nz_z


def sample_3sdir(
    counts_cz: ArrayLike,
    superphenotypes: ArrayLike,
    lambda_z: ArrayLike,
    key: jax.Array,
    *,
    n_draws: int = 1000,
    deep_counts_T: ArrayLike | None = None,
    lambda_bar: float | None = None,
) -> jax.Array:
    """Three-step Dirichlet (3sDir) sampling of joint ``p(c, z)`` realisations.

    Implements Sánchez et al. (2020) Section 4.3, separating large-scale sample
    variance (inflated by ``lambda_z`` across superphenotypes and redshift bins in
    Steps 1–2) from pure Poisson shot noise across phenotypes at fixed redshift
    (uninflated in Step 3). Reduces exactly to a single-step Dirichlet over ``(c, z)``
    when ``lambda_z == 1`` and superphenotypes are disjoint in redshift.

    Parameters
    ----------
    counts_cz : (n_deep, n_z) array
        Calibration galaxy counts ``M_{cz}`` in deep cell ``c`` and redshift bin ``z``.
    superphenotypes : (n_deep,) int array
        Superphenotype index ``T in {0, ..., n_T - 1}`` for each deep cell ``c``.
    lambda_z : (n_z,) array
        Variance inflation ``Var(N_z) / N_z = 1 + N_z SV(z)`` per redshift bin.
    key : jax.Array
        JAX PRNG key.
    n_draws : int
        Number of realisations to draw.
    deep_counts_T : (n_T,) array, optional
        Superphenotype counts from the full deep photometric sample (without needing
        redshifts) for Step 1. Defaults to ``sum_{c in T, z} counts_cz``.
    lambda_bar : float, optional
        Step-1 inflation factor ``bar(lambda)``. Defaults to the count-weighted mean
        ``sum_z lambda_z M_z / sum_z M_z``.

    Returns
    -------
    f_cz : (n_draws, n_deep, n_z) array
        Joint probability realisations summing to 1 over ``(c, z)`` per draw.
    """
    m_t_step1, m_tz, lam_bar_j, lam_t, m_cz, nz_c, nz_z = _prepare_3sdir_inputs(
        counts_cz, superphenotypes, lambda_z, deep_counts_T, lambda_bar
    )
    return _sample_3sdir_core(m_t_step1, m_tz, lam_bar_j, lam_t, m_cz, nz_c, nz_z, key, int(n_draws))


def twosom_nz_from_fcz(
    f_cz: ArrayLike,
    p_c_given_b: ArrayLike,
    *,
    z_grid: ArrayLike | None = None,
    z_edges: ArrayLike | None = None,
) -> jax.Array:
    """Map 3sDir ``f_cz`` draws ``(n_draws, n_deep, n_z)`` to tomographic ``n(z)`` ``(n_draws, n_bins, n_z)``."""
    f_cz = jnp.asarray(f_cz)
    p_cb = jnp.asarray(p_c_given_b, dtype=f_cz.dtype)
    f_c = jnp.sum(f_cz, axis=-1, keepdims=True)
    p_z_given_c = jnp.where(f_c > 0, f_cz / jnp.where(f_c > 0, f_c, 1.0), 0.0)
    raw = jnp.einsum("bc,dcz->dbz", p_cb, p_z_given_c)

    if z_edges is not None:
        dz = jnp.diff(jnp.asarray(z_edges, dtype=f_cz.dtype))
        norm = jnp.sum(raw * dz[None, None, :], axis=-1, keepdims=True)
    elif z_grid is not None:
        norm = jnp.trapezoid(raw, jnp.asarray(z_grid, dtype=f_cz.dtype), axis=-1)[..., None]
    else:
        norm = jnp.sum(raw, axis=-1, keepdims=True)

    return jnp.where(norm > 0, raw / jnp.where(norm > 0, norm, 1.0), 0.0)


def sample_3sdir_nz(
    counts_cz: ArrayLike,
    superphenotypes: ArrayLike,
    lambda_z: ArrayLike,
    p_c_given_b: ArrayLike,
    key: jax.Array,
    *,
    n_draws: int = 1000,
    deep_counts_T: ArrayLike | None = None,
    lambda_bar: float | None = None,
    z_grid: ArrayLike | None = None,
    z_edges: ArrayLike | None = None,
    batch_size: int = 250,
) -> jax.Array:
    """Stream 3sDir draws straight to tomographic ``n(z)`` ``(n_draws, n_bins, n_z)`` in bounded memory.

    Avoids materialising the full ``(n_draws, n_deep, n_z)`` array when drawing
    thousands of realisations on large deep SOMs (e.g. ``64 x 64`` cells).
    """
    n_draws = int(n_draws)
    bs = min(int(batch_size), n_draws)
    m_t_step1, m_tz, lam_bar_j, lam_t, m_cz, nz_c, nz_z = _prepare_3sdir_inputs(
        counts_cz, superphenotypes, lambda_z, deep_counts_T, lambda_bar
    )
    p_cb = jnp.asarray(p_c_given_b, dtype=m_cz.dtype)
    zg = None if z_grid is None else jnp.asarray(z_grid, dtype=m_cz.dtype)
    ze = None if z_edges is None else jnp.asarray(z_edges, dtype=m_cz.dtype)

    @jax.jit
    def _one_chunk(k):
        f_cz = _sample_3sdir_core(m_t_step1, m_tz, lam_bar_j, lam_t, m_cz, nz_c, nz_z, k, bs)
        return twosom_nz_from_fcz(f_cz, p_cb, z_grid=zg, z_edges=ze)

    n_chunks = (n_draws + bs - 1) // bs
    keys = jax.random.split(key, n_chunks)
    out = [_one_chunk(k) for k in keys]
    return jnp.concatenate(out, axis=0)[:n_draws]


# ---------------------------------------------------------------------------
# 4. Likelihood-Aware Weak-Lensing Modes (WL-modes) and Cosmic-Shear Metric
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class NzModes:
    """Likelihood-aware ``n(z)`` mode basis ``n(z | u) = mean + sum_k u_k decoder_k``.

    Attributes
    ----------
    z : (n_z,) array
    mean : (n_bin, n_z) array
    decoder : (n_modes, n_bin, n_z) array
    encoder : (n_modes, n_bin, n_z) array
    eigenvalues : (n_directions,) array
        Expected ``Delta chi^2`` carried by every ensemble direction, descending.
    """

    z: jax.Array
    mean: jax.Array
    decoder: jax.Array
    encoder: jax.Array
    eigenvalues: jax.Array

    @property
    def n_modes(self) -> int:
        return int(self.decoder.shape[0])

    @property
    def chi2_left(self) -> jax.Array:
        """Expected ``Delta chi^2`` discarded when keeping ``0, 1, ..., n_directions`` modes."""
        tail = jnp.cumsum(self.eigenvalues[::-1])[::-1]
        return jnp.concatenate([tail, jnp.zeros((1,), dtype=tail.dtype)])

    def decode(self, u: ArrayLike) -> jax.Array:
        """Evaluate ``n(z)`` at mode amplitudes ``u`` of shape ``(..., n_modes)``."""
        return self.mean + jnp.tensordot(jnp.asarray(u), self.decoder, axes=1)

    def encode(self, nz: ArrayLike) -> jax.Array:
        """Project ``nz`` of shape ``(..., n_bin, n_z)`` onto mode amplitudes."""
        delta = jnp.asarray(nz) - self.mean
        return jnp.tensordot(delta, self.encoder, axes=([-2, -1], [1, 2]))

    def tree_flatten(self):
        return (self.z, self.mean, self.decoder, self.encoder, self.eigenvalues), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


# @sc [decision:redshift_calibration.photometric_nz_method]
def fit_nz_modes(
    z: ArrayLike,
    realisations: ArrayLike,
    metric: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    threshold: float = 0.01,
    n_modes: int | None = None,
    rtol: float = 1e-12,
) -> NzModes:
    """Compress an ``n(z)`` ensemble into Fisher-weighted principal components (WL-modes).

    Whitens the ensemble covariance ``C_n = V Lambda V^T`` so ``n - mean = A w``
    with ``A = V Lambda^(1/2)``, forms the observable metric ``G = A^T F A`` via
    ``metric(mean, directions)``, and keeps the leading eigenvectors of ``G``.
    Matches ``sp_validation.nz.modes.fit`` (Bernstein et al. 2025 / d'Assignies).

    Parameters
    ----------
    z : (n_z,) array
    realisations : (n_real, n_bin, n_z) array
    metric : callable
        ``metric(mean, directions)`` returning ``(n_dir, n_dir)`` matrix ``A^T F A``.
    threshold : float
        Keep the fewest modes whose discarded expected ``chi^2`` is below
        ``threshold`` times the total (ignored when ``n_modes`` is set).
    n_modes : int, optional
        Fixed number of modes to keep.
    rtol : float
        Eigenvalue floor relative to the largest ensemble variance.
    """
    real = jnp.asarray(realisations, dtype=jnp.float64)
    n_real, n_bin, n_z = real.shape
    mean = jnp.mean(real, axis=0)
    flat = (real - mean).reshape(n_real, -1)

    # Exact eigendecomposition of sample covariance via SVD of centred draws
    _, s, vt = jnp.linalg.svd(flat, full_matrices=False)
    lam_all = (s * s) / (n_real - 1)
    keep = np.asarray(lam_all > rtol * lam_all[0])
    n_keep = int(np.sum(keep))
    lam = lam_all[:n_keep]
    vec = vt[:n_keep].T  # (D, n_keep)
    directions = (vec * jnp.sqrt(lam)[None, :]).T.reshape(n_keep, n_bin, n_z)

    g = jnp.asarray(metric(mean, directions), dtype=jnp.float64)
    lam_g, vec_g = jnp.linalg.eigh(0.5 * (g + g.T))
    lam_g = jnp.maximum(lam_g[::-1], 0.0)
    vec_g = vec_g[:, ::-1]

    if n_modes is None:
        tail = jnp.concatenate([jnp.cumsum(lam_g[::-1])[::-1], jnp.zeros((1,), dtype=lam_g.dtype)])
        total = tail[0]
        n_modes = 0 if float(total) == 0.0 else int(jnp.argmax(tail < threshold * total))

    vg = vec_g[:, :n_modes]
    decoder = jnp.tensordot(vg.T, directions, axes=1)
    encoder = ((vec / jnp.sqrt(lam)[None, :]) @ vg).T.reshape(n_modes, n_bin, n_z)
    return NzModes(
        z=jnp.asarray(z, dtype=jnp.float64),
        mean=mean,
        decoder=decoder,
        encoder=encoder,
        eigenvalues=lam_g,
    )


def fisher_metric(fisher: ArrayLike) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Metric ``A^T F A`` from a precomputed Fisher matrix over flattened ``(n_bin, n_z)``."""
    f_mat = jnp.asarray(fisher, dtype=jnp.float64)

    def _metric(mean: jax.Array, directions: jax.Array) -> jax.Array:
        a = directions.reshape(directions.shape[0], -1)
        return a @ f_mat @ a.T

    return _metric


def observable_metric(
    theory_fn: Callable[[jax.Array], jax.Array],
    cov: ArrayLike,
    *,
    batch_size: int | None = None,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Metric ``J^T C^{-1} J`` with exact JAX forward-mode derivatives ``jax.jvp``.

    Parameters
    ----------
    theory_fn : callable
        Differentiable JAX function mapping ``nz`` of shape ``(n_bin, n_z)`` to a
        1D data vector ``(n_data,)``.
    cov : (n_data, n_data) or (n_data,) array
        Data covariance matrix, or 1D diagonal variance vector.
    batch_size : int, optional
        If set, evaluate JVPs in batches of this size via ``jax.lax.map``.
    """
    cov_arr = jnp.asarray(cov, dtype=jnp.float64)

    def _metric(mean: jax.Array, directions: jax.Array) -> jax.Array:
        mean_j = jnp.asarray(mean, dtype=jnp.float64)
        dirs_j = jnp.asarray(directions, dtype=jnp.float64)

        def _jvp_one(d):
            _, jv = jax.jvp(theory_fn, (mean_j,), (d,))
            return jv

        if batch_size is None:
            jac_t = jax.vmap(_jvp_one)(dirs_j)  # (n_dir, n_data)
        else:
            jac_t = jax.lax.map(_jvp_one, dirs_j, batch_size=int(batch_size))
        jac = jac_t.T  # (n_data, n_dir)
        if cov_arr.ndim == 1:
            return jac.T @ (jac / cov_arr[:, None])
        return jac.T @ jnp.linalg.solve(cov_arr, jac)

    return _metric


def _lensing_efficiency(z: jax.Array, chi: jax.Array, pz: jax.Array) -> jax.Array:
    """Trapezoid integral ``I_i(z_a) = int_{z_a}^{z_max} dz' p_i(z') (1 - chi(z_a)/chi(z'))``."""
    dz = jnp.diff(z)  # (n_z - 1,)
    safe_chi = jnp.where(chi > 1e-6, chi, 1.0)
    g = jnp.where(chi[None, :] > 1e-6, pz / safe_chi[None, :], 0.0)

    seg0 = 0.5 * (pz[:, :-1] + pz[:, 1:]) * dz[None, :]
    seg1 = 0.5 * (g[:, :-1] + g[:, 1:]) * dz[None, :]

    zero_col = jnp.zeros((pz.shape[0], 1), dtype=pz.dtype)
    j0 = jnp.concatenate([jnp.cumsum(seg0[:, ::-1], axis=-1)[:, ::-1], zero_col], axis=-1)
    j1 = jnp.concatenate([jnp.cumsum(seg1[:, ::-1], axis=-1)[:, ::-1], zero_col], axis=-1)
    return j0 - chi[None, :] * j1


def _cosmic_shear_from_precomp(
    nz: jax.Array,
    z: jax.Array,
    chi: jax.Array,
    dz_dchi: jax.Array,
    growth: jax.Array,
    pk_zl: jax.Array,
    omega_m: jax.Array,
    h0_over_c: jax.Array,
    a_ia: float | jax.Array,
    f_pre: jax.Array,
) -> jax.Array:
    """Core differentiable Limber cosmic shear ``C_ell^{ij}`` given precomputed ``P(k, z)``."""
    norm = jnp.trapezoid(nz, z, axis=-1)
    pz = nz / jnp.where(norm > 0, norm, 1.0)[:, None]

    eff = _lensing_efficiency(z, chi, pz)
    q = (1.5 * omega_m * (h0_over_c * h0_over_c)) * (1.0 + z)[None, :] * chi[None, :] * eff
    if a_ia != 0.0:
        q = q - (a_ia * _C1_RHOCRIT * omega_m) * (pz / growth[None, :]) * dz_dchi[None, :]

    w_trap = 0.5 * jnp.concatenate([z[1:2] - z[0:1], z[2:] - z[:-2], z[-1:] - z[-2:-1]])
    safe_chi = jnp.where(chi > 1e-6, chi, 1.0)
    valid = (chi > 1e-6).astype(z.dtype)
    # dchi / chi^2 = dz / (dz_dchi * chi^2)
    geom = valid * w_trap / (dz_dchi * safe_chi * safe_chi)
    cls = jnp.einsum("iz,jz,zl,z->ijl", q, q, pk_zl, geom)
    return cls * f_pre[None, None, :]


def _precompute_shear_kernel(
    cosmo: theory.Cosmology,
    z: ArrayLike,
    ell: ArrayLike,
    *,
    pk_fn: Callable | None = None,
    matter_type: str = "total",
    ell_prefactor: bool = True,
):
    z_j = jnp.asarray(z, dtype=jnp.float64)
    ell_j = jnp.asarray(ell, dtype=jnp.float64)
    chi = theory.comoving_distance(cosmo, z_j)
    e_z = theory.hubble_e(cosmo, z_j)
    h0_over_c = (100.0 * jnp.asarray(cosmo.h, dtype=jnp.float64)) / theory.C_KMS
    dz_dchi = h0_over_c * e_z
    growth = theory.linear_growth(cosmo, z_j)

    safe_chi = jnp.where(chi > 1e-6, chi, 1.0)
    k_zl = jnp.where(
        chi[:, None] > 1e-6,
        (ell_j[None, :] + 0.5) / safe_chi[:, None],
        1.0,
    )
    if pk_fn is None:
        pk_zl = theory.nonlinear_matter_power(cosmo, k_zl, z_j, matter_type=matter_type)
    else:
        pk_zl = pk_fn(cosmo, k_zl, z_j)

    if ell_prefactor:
        f_pre = (ell_j + 2.0) * (ell_j + 1.0) * ell_j * (ell_j - 1.0) / ((ell_j + 0.5) ** 4)
    else:
        f_pre = jnp.ones_like(ell_j)

    return z_j, chi, dz_dchi, growth, pk_zl, jnp.asarray(cosmo.omega_m, dtype=jnp.float64), h0_over_c, f_pre


def cosmic_shear_cls(
    cosmo: theory.Cosmology,
    z: ArrayLike,
    nz: ArrayLike,
    ell: ArrayLike,
    *,
    pk_fn: Callable | None = None,
    matter_type: str = "total",
    a_ia: ArrayLike = 0.0,
    ell_prefactor: bool = True,
) -> jax.Array:
    """Limber cosmic-shear angular power spectra ``C_ell^{ij}`` of shape ``(n_bin, n_bin, n_ell)``.

    Uses ``narcissus.cosmology.theory`` for distances, growth, and ``P(k, z)`` (either the
    built-in Halofit or any ``pk_fn(cosmo, k, z)`` such as ``theory.make_cloelib_pk``).
    Differentiable with respect to ``nz``, ``cosmo``, and ``a_ia``.
    """
    nz_j = jnp.asarray(nz, dtype=jnp.float64)
    single = nz_j.ndim == 1
    if single:
        nz_j = nz_j[None, :]
    z_j, chi, dz_dchi, growth, pk_zl, om, h0c, f_pre = _precompute_shear_kernel(
        cosmo, z, ell, pk_fn=pk_fn, matter_type=matter_type, ell_prefactor=ell_prefactor
    )
    cls = _cosmic_shear_from_precomp(nz_j, z_j, chi, dz_dchi, growth, pk_zl, om, h0c, a_ia, f_pre)
    return cls[0, 0] if single else cls


def cosmic_shear_metric(
    cosmo: theory.Cosmology,
    z: ArrayLike,
    ell: ArrayLike,
    cov: ArrayLike,
    *,
    pk_fn: Callable | None = None,
    matter_type: str = "total",
    a_ia: ArrayLike = 0.0,
    ell_prefactor: bool = True,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """WL-modes observable metric for tomographic cosmic shear ``C_ell^{ij}`` (``i <= j``).

    Precomputes ``P(k, z)`` and background distances once, then evaluates exact
    ``jax.jvp`` derivatives along every ensemble direction through the Limber
    lensing integral. Data vector ordering is upper-triangular bin pairs
    ``(i, j)`` with ``0 <= i <= j < n_bin`` in row-major order, each carrying
    all ``len(ell)`` multipoles.
    """
    z_j, chi, dz_dchi, growth, pk_zl, om, h0c, f_pre = _precompute_shear_kernel(
        cosmo, z, ell, pk_fn=pk_fn, matter_type=matter_type, ell_prefactor=ell_prefactor
    )

    def _theory(nz: jax.Array) -> jax.Array:
        cls = _cosmic_shear_from_precomp(nz, z_j, chi, dz_dchi, growth, pk_zl, om, h0c, a_ia, f_pre)
        n_bin = cls.shape[0]
        ii, jj = np.triu_indices(n_bin)
        return cls[ii, jj].reshape(-1)

    return observable_metric(_theory, cov)


def gaussian_shear_covariance(
    cls: ArrayLike,
    ell: ArrayLike,
    f_sky: float,
    n_gal_arcmin2: ArrayLike,
    *,
    sigma_e: float = 0.26,
    delta_ell: ArrayLike | None = None,
) -> jax.Array:
    """Gaussian (Knox) covariance for upper-triangular tomographic shear spectra ``C_ell^{ij}``.

    Parameters
    ----------
    cls : (n_bin, n_bin, n_ell) array
        Signal angular power spectra ``C_ell^{ij}``.
    ell : (n_ell,) array
        Multipole centres.
    f_sky : float
        Observed sky fraction.
    n_gal_arcmin2 : (n_bin,) array
        Effective galaxy number density per tomographic bin in arcmin^-2.
    sigma_e : float
        Per-component intrinsic ellipticity dispersion (noise ``N_ell = sigma_e^2 / n_bar``).
    delta_ell : (n_ell,) array, optional
        Bandpower widths. Defaults to bin spacings inferred from ``ell``.

    Returns
    -------
    cov : (n_pairs * n_ell, n_pairs * n_ell) array
        Block-diagonal covariance matching ``cosmic_shear_metric``'s ordering.
    """
    cls_j = jnp.asarray(cls, dtype=jnp.float64)
    ell_j = jnp.asarray(ell, dtype=jnp.float64)
    n_bin, _, n_ell = cls_j.shape
    arcmin2_to_sr = (math.pi / (180.0 * 60.0)) ** 2
    n_bar_sr = jnp.asarray(n_gal_arcmin2, dtype=jnp.float64) / arcmin2_to_sr
    noise = (sigma_e * sigma_e) / n_bar_sr  # (n_bin,)
    c_tot = cls_j + jnp.diag(noise)[:, :, None]

    if delta_ell is None:
        if n_ell == 1:
            dl = jnp.ones((1,), dtype=jnp.float64)
        else:
            edges = jnp.concatenate([
                ell_j[:1] - 0.5 * (ell_j[1:2] - ell_j[:1]),
                0.5 * (ell_j[:-1] + ell_j[1:]),
                ell_j[-1:] + 0.5 * (ell_j[-1:] - ell_j[-2:-1]),
            ])
            dl = jnp.diff(edges)
    else:
        dl = jnp.asarray(delta_ell, dtype=jnp.float64)

    n_modes = (2.0 * ell_j + 1.0) * f_sky * dl
    ii, jj = np.triu_indices(n_bin)
    n_pairs = len(ii)
    cov = np.zeros((n_pairs * n_ell, n_pairs * n_ell), dtype=np.float64)
    c_np = np.asarray(c_tot)
    nm_np = np.asarray(n_modes)
    for p, (i, j) in enumerate(zip(ii, jj)):
        for q, (k, l) in enumerate(zip(ii, jj)):
            val = (c_np[i, k] * c_np[j, l] + c_np[i, l] * c_np[j, k]) / nm_np
            idx_p = p * n_ell + np.arange(n_ell)
            idx_q = q * n_ell + np.arange(n_ell)
            cov[idx_p, idx_q] = val
    return jnp.asarray(cov)
