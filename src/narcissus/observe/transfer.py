"""Transfer-function emulator: from a truth catalogue and survey conditions to a measured catalogue.

A survey pipeline turns every true object into a detection or a non-detection
and, when detected, into measured fluxes, sizes and shapes. Synthetic-source
injection (Balrog, SKiLLS, `narcissus.images`) samples that mapping object by
object; this module learns it from such a matched truth-to-measurement table
and then applies it to any truth catalogue without rendering pixels.

The emulator has three fitted layers, each a pure-JAX function of a table of
named per-object *inputs* (true properties, the local survey conditions at the
object's position and its local-blending features, in whatever units the user
chooses):

- `fit_detection` / `detection_probability`: a calibrated probability
  ``P_det(inputs)`` that the object enters the measured catalogue (detection
  together with any quality cuts folded into the label).
- `fit_measurement` / `sample_measurement`: a conditional density
  ``p(outputs | inputs, detected)`` over named scalar measured quantities, a
  mixture of full-covariance Gaussians whose weights, means and covariances are
  neural-network functions of the inputs (a mixture density network).
- `fit_shapes` / `fit_shear_response` / `sample_shapes`: an explicit spin-2
  layer ``e_obs = A e_int + R gamma + alpha e_psf + c + sigma n`` whose spin-0
  coefficients are functions of the inputs, with the shear response ``R``
  fitted from paired sheared measurement arms.

`apply` chains the three, `draw_latents` draws the latent arrays `apply` consumes,
and `observer` wraps a fitted model for `narcissus.observe.selection.selection_function`.
`neighbour_features` computes local-blending inputs from a catalogue of neighbours.
`save` and `load` write and read a fitted `TransferModel` as a pickle-free ``.npz`` file.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
import json
import math
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Bool, Float
import numpy as np

__all__ = [
    "Detection",
    "Measurement",
    "Shapes",
    "ShearResponse",
    "ShearCoupling",
    "TransferModel",
    "fit_detection",
    "detection_probability",
    "fit_measurement",
    "measurement_log_prob",
    "measurement_marginal_cdf",
    "measurement_box_prob",
    "measurement_expectation",
    "sample_measurement",
    "fit_shapes",
    "fit_shear_response",
    "fit_shear_selection",
    "fit_shear_coupling",
    "lensed_ellipticity",
    "sample_shapes",
    "draw_latents",
    "apply",
    "observer",
    "neighbour_features",
    "save",
    "load",
]

Params = list[tuple[jax.Array, jax.Array]]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Detection:
    """Calibrated detection probability ``P_det(inputs)``.

    Attributes
    ----------
    params
        Multilayer-perceptron weights ``[(W, b), ...]`` mapping standardised
        inputs to one logit.
    mean, scale
        Input standardisation, shape ``(D,)``.
    calibration
        Platt recalibration ``(a, b)`` of the logit, ``logit' = a * logit + b``,
        fitted on held-out rows.
    input_names
        Names of the ``D`` input columns, in order.
    ellipticity_slope
        Optional length-3 array ``(beta, e_sq_ref, delta)`` adding
        ``delta + beta * (|e|^2 - e_sq_ref)`` to the calibrated logit when a
        measured ellipticity ``e`` is supplied, encoding shear selection bias.
    """

    params: Params
    mean: jax.Array
    scale: jax.Array
    calibration: jax.Array
    input_names: tuple[str, ...] = field(metadata=dict(static=True))
    ellipticity_slope: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Measurement:
    """Mixture-density model of measured quantities given inputs and detection.

    Attributes
    ----------
    params
        Network weights mapping standardised inputs to the mixture parameters.
    mean, scale
        Input standardisation, shape ``(D,)``.
    out_mean, out_scale
        Output standardisation, shape ``(K,)``.
    out_min, out_max
        Range of each output in the training set, shape ``(K,)``; draws are
        clipped to it.
    n_components
        Number of Gaussian components.
    input_names, output_names
        Names of the ``D`` input and ``K`` output columns.
    """

    params: Params
    mean: jax.Array
    scale: jax.Array
    out_mean: jax.Array
    out_scale: jax.Array
    out_min: jax.Array
    out_max: jax.Array
    n_components: int = field(metadata=dict(static=True))
    input_names: tuple[str, ...] = field(metadata=dict(static=True))
    output_names: tuple[str, ...] = field(metadata=dict(static=True))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Shapes:
    """Spin-2 shape transfer ``e_obs = A e_int + alpha e_psf + c + sigma n``.

    Attributes
    ----------
    params
        Network weights mapping standardised inputs to ``(A, alpha, log sigma)``.
    mean, scale
        Input standardisation, shape ``(D,)``.
    additive
        Constant additive term ``c = (c1, c2)``.
    input_names
        Names of the ``D`` input columns.
    """

    params: Params
    mean: jax.Array
    scale: jax.Array
    additive: jax.Array
    input_names: tuple[str, ...] = field(metadata=dict(static=True))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ShearResponse:
    """Shear response ``R(inputs)`` of the measured ellipticity to a true shear.

    Attributes
    ----------
    params
        Network weights mapping standardised inputs to ``R``.
    mean, scale
        Input standardisation, shape ``(D,)``.
    selection
        Constant selection response ``R_sel`` of the catalogue mean shear, added
        to the per-object response when the catalogue-level shear is formed.
    input_names
        Names of the ``D`` input columns.
    """

    params: Params
    mean: jax.Array
    scale: jax.Array
    selection: jax.Array
    input_names: tuple[str, ...] = field(metadata=dict(static=True))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ShearCoupling:
    """Noise-coupled shear-observable shifts and response-residual slopes from paired sheared arms.

    Attributes
    ----------
    obs_params
        Optional MLP mapping standardised ``inputs`` to the residual observable-shear shift
        ``delta_xi_k(x) = E[0.5 * (dy_k/dgamma) . e_obs | x] - xi_geom_k(x)`` for each
        output in ``obs_output_names``.
    resp_params
        Optional MLP mapping standardised ``inputs`` to linear slopes ``c_R(x)`` of
        ``R_gamma(x, y) - R_gamma(x)`` against centred measured residuals ``y - E[y | x]``
        for each output in ``resp_output_names``.
    mean, scale
        Input standardisation, shape ``(D,)``.
    input_names
        Names of the ``D`` input columns.
    obs_output_names
        Measured output names predicted by ``obs_params``.
    resp_output_names
        Measured output names whose centred residuals are weighted by ``resp_params``.
    """

    mean: jax.Array
    scale: jax.Array
    input_names: tuple[str, ...] = field(metadata=dict(static=True))
    obs_params: Params | None = None
    obs_output_names: tuple[str, ...] = field(default=(), metadata=dict(static=True))
    resp_params: Params | None = None
    resp_output_names: tuple[str, ...] = field(default=(), metadata=dict(static=True))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TransferModel:
    """A fitted emulator: detection, and optionally measured quantities, shapes, shear response, and coupling.

    A model with only a detection layer is a selection-function emulator.
    """

    detection: Detection
    measurement: Measurement | None = None
    shapes: Shapes | None = None
    response: ShearResponse | None = None
    coupling: ShearCoupling | None = None


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


# @sc [decision:observe_and_transfer.transfer_emulator_architecture]
def fit_detection(
    inputs: Mapping[str, jax.Array],
    detected: jax.Array,
    *,
    key: jax.Array,
    weight: jax.Array | None = None,
    hidden: Sequence[int] = (128, 128, 128),
    steps: int = 20_000,
    batch_size: int = 8192,
    learning_rate: float = 2e-3,
    calibration_fraction: float = 0.1,
) -> Detection:
    """Fit a calibrated detection probability by weighted logistic regression.

    A multilayer perceptron is trained on a random ``1 - calibration_fraction``
    of the rows by minimising the binary cross-entropy; a two-parameter Platt
    recalibration of its logit is then fitted on the remaining rows so that
    predicted probabilities match observed frequencies on data the network
    never saw.

    Parameters
    ----------
    inputs
        Mapping from input name to a length-``N`` array (true properties,
        conditions, blending features).
    detected
        Length-``N`` boolean label: the object is in the measured catalogue.
    key
        JAX PRNG key for initialisation, the split and minibatches.
    weight
        Optional length-``N`` sample weights (for example inverse-density
        weights that balance crowding regimes).
    hidden
        Hidden-layer widths of the network.
    steps, batch_size, learning_rate
        Adam optimisation settings (cosine-decayed learning rate).
    calibration_fraction
        Fraction of rows held out for the recalibration.

    Returns
    -------
    Detection
        The fitted model; `detection_probability` evaluates it.
    """
    names = tuple(inputs)
    x = _stack(inputs, names)
    y = jnp.asarray(detected, dtype=jnp.float32)
    w = jnp.ones_like(y) if weight is None else jnp.asarray(weight, dtype=jnp.float32)
    mean, scale = _moments(x)
    xs = (x - mean) / scale

    k_split, k_init, k_fit = jax.random.split(key, 3)
    hold = jax.random.uniform(k_split, (x.shape[0],)) < calibration_fraction
    fit_idx = jnp.nonzero(~hold)[0]
    cal_idx = jnp.nonzero(hold)[0]

    params = _init_mlp(k_init, (x.shape[1], *hidden, 1))
    params = _adam(_detection_loss, params, (xs[fit_idx], y[fit_idx], w[fit_idx]),
                   key=k_fit, steps=steps, batch_size=batch_size, learning_rate=learning_rate)

    logit = _mlp(params, xs[cal_idx])[:, 0]
    ab = jnp.array([1.0, 0.0], logit.dtype)
    for _ in range(30):
        ab = _platt_step(ab, logit, y[cal_idx], w[cal_idx])
    return Detection(params=params, mean=mean, scale=scale, calibration=ab, input_names=names)


def detection_probability(
    model: Detection,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    *,
    e: Float[ArrayLike, "n 2"] | None = None,
) -> Float[Array, " n"]:
    """Calibrated detection probability, shape ``(N,)``, in ``(0, 1)``.

    Differentiable with respect to every input column and, when
    ``model.ellipticity_slope`` and ``e`` are supplied, with respect to ``e``.
    """
    xs = (_stack(inputs, model.input_names) - model.mean) / model.scale
    logit = model.calibration[0] * _mlp(model.params, xs)[:, 0] + model.calibration[1]
    if model.ellipticity_slope is not None and e is not None:
        e_arr = jnp.asarray(e, dtype=logit.dtype)
        e_sq = jnp.sum(e_arr ** 2, axis=-1)
        beta, e_sq_ref, delta = model.ellipticity_slope[0], model.ellipticity_slope[1], model.ellipticity_slope[2]
        logit = logit + delta + beta * (e_sq - e_sq_ref)
    return jax.nn.sigmoid(logit)


# ---------------------------------------------------------------------------
# Measured quantities
# ---------------------------------------------------------------------------


# @sc [decision:observe_and_transfer.transfer_emulator_architecture]
def fit_measurement(
    inputs: Mapping[str, jax.Array],
    outputs: Mapping[str, jax.Array],
    *,
    key: jax.Array,
    weight: jax.Array | None = None,
    n_components: int = 8,
    hidden: Sequence[int] = (128, 128, 128),
    steps: int = 30_000,
    batch_size: int = 8192,
    learning_rate: float = 2e-3,
) -> Measurement:
    """Fit a mixture density network ``p(outputs | inputs)`` on detected objects.

    The network maps the standardised inputs to the weights, means and
    Cholesky factors of ``n_components`` full-covariance Gaussians over the
    standardised outputs, and is trained by minimising the weighted negative
    log-likelihood. Outputs should be transformed by the caller to an
    unbounded, roughly symmetric scale (for example magnitude differences, or
    ``log(s/n - threshold)`` for a quantity cut at a threshold).

    Parameters
    ----------
    inputs
        Mapping from input name to a length-``N`` array, detected objects only.
    outputs
        Mapping from output name to a length-``N`` array of measured quantities.
    key
        JAX PRNG key for initialisation and minibatches.
    weight
        Optional length-``N`` sample weights.
    n_components, hidden
        Mixture size and hidden-layer widths.
    steps, batch_size, learning_rate
        Adam optimisation settings.

    Returns
    -------
    Measurement
        The fitted model; `sample_measurement` and `measurement_log_prob` evaluate it.
    """
    names = tuple(inputs)
    out_names = tuple(outputs)
    x = _stack(inputs, names)
    y = _stack(outputs, out_names)
    w = jnp.ones(x.shape[0], jnp.float32) if weight is None else jnp.asarray(weight, jnp.float32)
    mean, scale = _moments(x)
    out_mean, out_scale = _moments(y)
    xs = (x - mean) / scale
    ys = (y - out_mean) / out_scale
    n_out = y.shape[1]
    n_head = n_components * (1 + n_out + n_out * (n_out + 1) // 2)

    k_init, k_fit = jax.random.split(key)
    params = _init_mlp(k_init, (x.shape[1], *hidden, n_head))
    params = _adam(_measurement_loss, params, (xs, ys, w), key=k_fit, steps=steps,
                   batch_size=batch_size, learning_rate=learning_rate)
    return Measurement(params=params, mean=mean, scale=scale, out_mean=out_mean, out_scale=out_scale,
                       out_min=jnp.min(y, axis=0), out_max=jnp.max(y, axis=0),
                       n_components=n_components, input_names=names, output_names=out_names)


def measurement_log_prob(
    model: Measurement,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    outputs: Mapping[str, Float[ArrayLike, " n"]],
) -> Float[Array, " n"]:
    """Log density of the measured outputs given the inputs, shape ``(N,)``.

    In the units of the outputs as given (the Jacobian of the output
    standardisation is included). Differentiable with respect to inputs and outputs.
    """
    xs = (_stack(inputs, model.input_names) - model.mean) / model.scale
    ys = (_stack(outputs, model.output_names) - model.out_mean) / model.out_scale
    return _mixture_log_prob(model.params, xs, ys, model.n_components) - jnp.sum(jnp.log(model.out_scale))


def _norm_cdf(x: Array) -> Array:
    """Standard normal CDF with finite derivatives far into the tails."""
    return 0.5 * jax.scipy.special.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: Array) -> Array:
    """Standard normal inverse CDF clipped away from 0 and 1 for finite gradients."""
    return math.sqrt(2.0) * jax.scipy.special.erfinv(2.0 * jnp.clip(p, 1e-9, 1.0 - 1e-9) - 1.0)


def _sub_gaussian(
    model: Measurement,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    outputs: Sequence[str],
) -> tuple[Array, Array, Array]:
    """Mixture weights ``(N, C)``, means ``(N, C, D)``, and Cholesky factors ``(N, C, D, D)`` in raw output units."""
    xs = (_stack(inputs, model.input_names) - model.mean) / model.scale
    n_out = len(model.output_names)
    logits, mu, prec = _mixture_params(model.params, xs, model.n_components, n_out)
    eye = jnp.broadcast_to(jnp.eye(n_out, dtype=prec.dtype), prec.shape)
    inv_l = jax.lax.linalg.triangular_solve(prec, eye, left_side=True, lower=True, transpose_a=False)
    # Guard dead near-zero-weight MDN components whose triangular inverse can overflow before weighting.
    inv_l = jnp.clip(jnp.nan_to_num(inv_l, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
    sub_idx = np.array([model.output_names.index(name) for name in outputs], dtype=np.int32)
    inv_sub = inv_l[..., :, sub_idx]
    scale_s = model.out_scale[sub_idx]
    mean_s = model.out_mean[sub_idx]
    mu_raw = mu[..., sub_idx] * scale_s + mean_s
    inv_raw = inv_sub * scale_s[None, None, None, :]
    d = len(outputs)
    if d == 1:
        chol = jnp.sqrt(jnp.sum(inv_raw**2, axis=-2) + 1e-12 * (scale_s[0] ** 2))[..., None]
    else:
        # QR of inv_raw gives R with R^T R = inv_raw^T inv_raw = cov_raw without squaring the condition number.
        r = jnp.linalg.qr(inv_raw, mode="r")
        chol = jnp.swapaxes(r, -1, -2)
        diag = jnp.diagonal(chol, axis1=-2, axis2=-1)
        sign = jnp.where(diag < 0.0, -1.0, 1.0)
        chol = chol * sign[..., None, :]
        min_diag = 1e-6 * scale_s
        eye_d = jnp.eye(d, dtype=chol.dtype)
        chol = jnp.where(eye_d.astype(bool), jnp.maximum(chol, min_diag), chol)
    return jax.nn.softmax(logits, axis=-1), mu_raw, chol


def _bound_prob(
    bound: ArrayLike | None,
    mean: Array,
    sd: Array,
    *,
    is_upper: bool,
    n: int,
    dtype: Any,
) -> Array:
    """Normal CDF at ``bound``, returning exact 0 (lower) or 1 (upper) when ``bound is None``."""
    if bound is None:
        return jnp.ones_like(mean) if is_upper else jnp.zeros_like(mean)
    b = jnp.broadcast_to(jnp.asarray(bound, dtype=dtype), (n,))
    b = b.reshape((n,) + (1,) * (mean.ndim - 1))
    return _norm_cdf((b - mean) / sd)


def measurement_marginal_cdf(
    model: Measurement,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    outputs: Mapping[str, Float[ArrayLike, " n"]],
) -> dict[str, Float[Array, " n"]]:
    """Marginal predictive CDF of each measured output at its observed value.

    For a well-calibrated model the returned values (the probability integral
    transform) are uniform on ``[0, 1]`` for each output. Differentiable.

    Returns
    -------
    dict
        Output name to length-``N`` array in ``[0, 1]``.
    """
    xs = (_stack(inputs, model.input_names) - model.mean) / model.scale
    ys = (_stack(outputs, model.output_names) - model.out_mean) / model.out_scale
    n_out = ys.shape[1]
    logits, mu, prec = _mixture_params(model.params, xs, model.n_components, n_out)
    eye = jnp.broadcast_to(jnp.eye(n_out, dtype=prec.dtype), prec.shape)
    inv_l = jax.lax.linalg.triangular_solve(prec, eye, left_side=True, lower=True, transpose_a=False)
    inv_l = jnp.clip(jnp.nan_to_num(inv_l, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
    sd = jnp.sqrt(jnp.sum(inv_l ** 2, axis=-2) + 1e-12)
    cdf = _norm_cdf((ys[:, None, :] - mu) / sd)
    pit = jnp.sum(jax.nn.softmax(logits, axis=-1)[..., None] * cdf, axis=1)
    return {name: pit[:, i] for i, name in enumerate(model.output_names)}


def _box_prob_from_gaussian(
    weights: Array,
    mu: Array,
    chol: Array,
    outputs: tuple[str, ...],
    bounds: Mapping[str, tuple[ArrayLike | None, ArrayLike | None]],
    *,
    n_quad: int = 6,
) -> Array:
    """Evaluate Genz-Cholesky box probability from precomputed Gaussian-mixture moments."""
    d = len(outputs)
    n = weights.shape[0]
    dtype = weights.dtype
    lo_list = [bounds[name][0] for name in outputs]
    hi_list = [bounds[name][1] for name in outputs]

    pe0 = _bound_prob(lo_list[0], mu[..., 0], chol[..., 0, 0], is_upper=False, n=n, dtype=dtype)
    pd0 = _bound_prob(hi_list[0], mu[..., 0], chol[..., 0, 0], is_upper=True, n=n, dtype=dtype)
    p0 = jnp.maximum(pd0 - pe0, 0.0)
    if d == 1:
        return jnp.sum(weights * p0, axis=-1)

    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    u = jnp.asarray(0.5 * (gl_x + 1.0), dtype=dtype)
    w_gl = jnp.asarray(0.5 * gl_w, dtype=dtype)

    z0 = _norm_ppf(pe0[..., None] + p0[..., None] * u[None, None, :])
    m1 = mu[..., 1:2] + chol[..., 1, 0:1] * z0
    s1 = chol[..., 1, 1:2]
    pe1 = _bound_prob(lo_list[1], m1, s1, is_upper=False, n=n, dtype=dtype)
    pd1 = _bound_prob(hi_list[1], m1, s1, is_upper=True, n=n, dtype=dtype)
    p1 = jnp.maximum(pd1 - pe1, 0.0)
    if d == 2:
        prob_c = p0 * jnp.einsum("...q,q->...", p1, w_gl)
        return jnp.sum(weights * prob_c, axis=-1)

    z1 = _norm_ppf(pe1[..., None] + p1[..., None] * u[None, None, None, :])
    m2 = mu[..., 2:3, None] + chol[..., 2, 0:1, None] * z0[..., None] + chol[..., 2, 1:2, None] * z1
    s2 = chol[..., 2, 2:3, None]
    pe2 = _bound_prob(lo_list[2], m2, s2, is_upper=False, n=n, dtype=dtype)
    pd2 = _bound_prob(hi_list[2], m2, s2, is_upper=True, n=n, dtype=dtype)
    p2 = jnp.maximum(pd2 - pe2, 0.0)
    prob_c = p0 * jnp.einsum("...ij,i,j->...", p1[..., None] * p2, w_gl, w_gl)
    return jnp.sum(weights * prob_c, axis=-1)


def measurement_box_prob(
    model: Measurement,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    bounds: Mapping[str, tuple[ArrayLike | None, ArrayLike | None]],
    *,
    n_quad: int = 6,
) -> Float[Array, " n"]:
    """Exact smooth probability ``P(lo <= y <= hi | inputs)`` under the measurement MDN.

    Supports cuts on 1, 2, or 3 measured outputs using Genz's Cholesky transform
    with Gauss-Legendre quadrature (closed-form normal CDF in 1D, 1D quadrature
    in 2D, 2D quadrature in 3D). Differentiable with respect to ``inputs`` and
    every finite bound in ``bounds``.
    """
    outputs = tuple(bounds)
    d = len(outputs)
    if d == 0:
        n = jnp.asarray(next(iter(inputs.values()))).shape[0]
        return jnp.ones(n, dtype=model.out_mean.dtype)
    if d > 3:
        raise ValueError(f"measurement_box_prob supports up to 3 bounded outputs; got {d}")

    weights, mu, chol = _sub_gaussian(model, inputs, outputs)
    return _box_prob_from_gaussian(weights, mu, chol, outputs, bounds, n_quad=n_quad)


def _expectation_from_gaussian(
    weights: Array,
    mu: Array,
    chol: Array,
    fn: Callable[[dict[str, Array]], Any],
    out_names: tuple[str, ...],
    bounds: Mapping[str, tuple[ArrayLike | None, ArrayLike | None]] | None = None,
    *,
    n_quad: int = 4,
) -> Any:
    """Evaluate exact quadrature expectation from precomputed Gaussian-mixture moments."""
    d = len(out_names)
    n, n_comp = weights.shape
    dtype = weights.dtype
    has_bounds = bounds is not None and any(
        bounds.get(name, (None, None)) != (None, None) for name in out_names
    )

    if not has_bounds:
        gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
        nodes_1d = math.sqrt(2.0) * gh_x
        wts_1d = gh_w / math.sqrt(math.pi)
        grids = np.meshgrid(*([nodes_1d] * d), indexing="ij")
        z_pts = jnp.asarray(np.stack([g.ravel() for g in grids], axis=-1), dtype=dtype)
        w_grids = np.meshgrid(*([wts_1d] * d), indexing="ij")
        w_pts = jnp.asarray(np.prod(np.stack([g.ravel() for g in w_grids], axis=0), axis=0), dtype=dtype)
        y_pts = mu[:, :, None, :] + jnp.einsum("ncjk,mk->ncmj", chol, z_pts)
        y_dict = {name: y_pts[..., k] for k, name in enumerate(out_names)}
        vals = fn(y_dict)
        comp_w = weights[:, :, None] * w_pts[None, None, :]
        return jax.tree_util.tree_map(
            lambda v: jnp.sum(comp_w.reshape(comp_w.shape + (1,) * (v.ndim - 3)) * v, axis=(1, 2)),
            vals,
        )

    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    u = jnp.asarray(0.5 * (gl_x + 1.0), dtype=dtype)
    w_gl = jnp.asarray(0.5 * gl_w, dtype=dtype)
    lo_list = [bounds.get(name, (None, None))[0] for name in out_names]
    hi_list = [bounds.get(name, (None, None))[1] for name in out_names]

    pe0 = _bound_prob(lo_list[0], mu[..., 0], chol[..., 0, 0], is_upper=False, n=n, dtype=dtype)
    pd0 = _bound_prob(hi_list[0], mu[..., 0], chol[..., 0, 0], is_upper=True, n=n, dtype=dtype)
    p0 = jnp.maximum(pd0 - pe0, 0.0)
    z0 = _norm_ppf(pe0[..., None] + p0[..., None] * u[None, None, :])
    y0 = mu[..., 0:1] + chol[..., 0, 0:1] * z0

    if d == 1:
        y_dict = {out_names[0]: y0}
        comp_w = weights[:, :, None] * p0[:, :, None] * w_gl[None, None, :]
    elif d == 2:
        m1 = mu[..., 1:2] + chol[..., 1, 0:1] * z0
        s1 = chol[..., 1, 1:2]
        pe1 = _bound_prob(lo_list[1], m1, s1, is_upper=False, n=n, dtype=dtype)
        pd1 = _bound_prob(hi_list[1], m1, s1, is_upper=True, n=n, dtype=dtype)
        p1 = jnp.maximum(pd1 - pe1, 0.0)
        z1 = _norm_ppf(pe1[..., None] + p1[..., None] * u[None, None, None, :])
        y1 = m1[..., None] + s1[..., None] * z1
        y0_2 = jnp.broadcast_to(y0[..., None], y1.shape)
        m_pts = n_quad * n_quad
        y_dict = {out_names[0]: y0_2.reshape(n, n_comp, m_pts), out_names[1]: y1.reshape(n, n_comp, m_pts)}
        w2 = (p0[..., None, None] * p1[..., None] * w_gl[None, None, :, None] * w_gl[None, None, None, :]).reshape(
            n, n_comp, m_pts
        )
        comp_w = weights[:, :, None] * w2
    else:
        m1 = mu[..., 1:2] + chol[..., 1, 0:1] * z0
        s1 = chol[..., 1, 1:2]
        pe1 = _bound_prob(lo_list[1], m1, s1, is_upper=False, n=n, dtype=dtype)
        pd1 = _bound_prob(hi_list[1], m1, s1, is_upper=True, n=n, dtype=dtype)
        p1 = jnp.maximum(pd1 - pe1, 0.0)
        z1 = _norm_ppf(pe1[..., None] + p1[..., None] * u[None, None, None, :])
        y1 = m1[..., None] + s1[..., None] * z1
        m2 = mu[..., 2:3, None] + chol[..., 2, 0:1, None] * z0[..., None] + chol[..., 2, 1:2, None] * z1
        s2 = chol[..., 2, 2:3, None]
        pe2 = _bound_prob(lo_list[2], m2, s2, is_upper=False, n=n, dtype=dtype)
        pd2 = _bound_prob(hi_list[2], m2, s2, is_upper=True, n=n, dtype=dtype)
        p2 = jnp.maximum(pd2 - pe2, 0.0)
        z2 = _norm_ppf(pe2[..., None] + p2[..., None] * u[None, None, None, None, :])
        y2 = m2[..., None] + s2[..., None] * z2
        y0_3 = jnp.broadcast_to(y0[..., None, None], y2.shape)
        y1_3 = jnp.broadcast_to(y1[..., None], y2.shape)
        m_pts = n_quad ** 3
        y_dict = {
            out_names[0]: y0_3.reshape(n, n_comp, m_pts),
            out_names[1]: y1_3.reshape(n, n_comp, m_pts),
            out_names[2]: y2.reshape(n, n_comp, m_pts),
        }
        w3 = (
            p0[..., None, None, None]
            * p1[..., None, None]
            * p2[..., None]
            * w_gl[None, None, :, None, None]
            * w_gl[None, None, None, :, None]
            * w_gl[None, None, None, None, :]
        ).reshape(n, n_comp, m_pts)
        comp_w = weights[:, :, None] * w3

    vals = fn(y_dict)
    return jax.tree_util.tree_map(
        lambda v: jnp.sum(comp_w.reshape(comp_w.shape + (1,) * (v.ndim - 3)) * v, axis=(1, 2)),
        vals,
    )


def measurement_expectation(
    model: Measurement,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    fn: Callable[[dict[str, Array]], Any],
    *,
    outputs: Sequence[str],
    bounds: Mapping[str, tuple[ArrayLike | None, ArrayLike | None]] | None = None,
    n_quad: int = 4,
) -> Any:
    """Exact smooth expectation ``E[1_{y in bounds} fn(y) | inputs]`` under the measurement MDN.

    Supports 1, 2, or 3 outputs in ``outputs``. Without finite bounds, uses
    tensor-product Gauss-Hermite quadrature on each Gaussian component; with
    any finite bound, uses Genz's transform with tensor-product Gauss-Legendre
    quadrature on ``[0, 1]^D``. ``fn`` receives a dict mapping each name in
    ``outputs`` to an array of shape ``(N, C, M)`` and returns an array or
    pytree of arrays with leading shape ``(N, C, M)``. Differentiable.
    """
    out_names = tuple(outputs)
    d = len(out_names)
    if d < 1 or d > 3:
        raise ValueError(f"measurement_expectation supports 1 to 3 outputs; got {d}")

    weights, mu, chol = _sub_gaussian(model, inputs, out_names)
    return _expectation_from_gaussian(weights, mu, chol, fn, out_names, bounds=bounds, n_quad=n_quad)


def sample_measurement(
    model: Measurement,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    u_component: Float[ArrayLike, " n"],
    z_measurement: Float[ArrayLike, " n k"],
) -> dict[str, Float[Array, " n"]]:
    """Map explicit latents to one set of measured quantities per object.

    ``u_component`` (uniform on ``[0, 1)``, shape ``(N,)``) selects the
    mixture component by inverse-CDF lookup, and ``z_measurement`` (unit
    normal, shape ``(N, K)``) supplies the reparameterised Gaussian draw. For
    fixed latents the map is deterministic and differentiable with respect to
    the inputs and ``z_measurement`` through the chosen component's mean and
    covariance (not through the discrete component index). Draws are clipped to
    the range of the training outputs.

    Returns
    -------
    dict
        Output name to length-``N`` array.
    """
    xs = (_stack(inputs, model.input_names) - model.mean) / model.scale
    n_out = model.out_mean.shape[0]
    logits, mu, tri = _mixture_params(model.params, xs, model.n_components, n_out, precision=False)
    cdf = jnp.cumsum(jax.nn.softmax(logits, axis=-1), axis=-1)
    u = jnp.asarray(u_component, dtype=cdf.dtype)
    comp = jnp.sum(u[:, None] >= cdf[:, :-1], axis=-1)
    mu_c = jnp.take_along_axis(mu, comp[:, None, None], axis=1)[:, 0]
    prec_c = _precision(jnp.take_along_axis(tri, comp[:, None, None], axis=1)[:, 0], n_out)
    z = jnp.asarray(z_measurement, dtype=mu_c.dtype)
    y = (mu_c + _solve_upper(prec_c, z)) * model.out_scale + model.out_mean
    y = jnp.clip(y, model.out_min, model.out_max)
    return {name: y[:, i] for i, name in enumerate(model.output_names)}


# ---------------------------------------------------------------------------
# Shapes and shear response
# ---------------------------------------------------------------------------


def fit_shapes(
    inputs: Mapping[str, jax.Array],
    e_int: jax.Array,
    e_psf: jax.Array,
    e_obs: jax.Array,
    *,
    key: jax.Array,
    weight: jax.Array | None = None,
    hidden: Sequence[int] = (64, 64),
    steps: int = 20_000,
    batch_size: int = 8192,
    learning_rate: float = 2e-3,
) -> Shapes:
    """Fit the spin-2 shape transfer ``e_obs = A e_int + alpha e_psf + c + sigma n``.

    ``A``, ``alpha`` and ``sigma`` are spin-0 functions of the inputs (a small
    network), ``c`` is a constant spin-2 offset and ``n`` a unit isotropic
    Gaussian, so the layer is rotation-equivariant by construction: rotating
    ``e_int`` and ``e_psf`` by an angle rotates the predicted ``e_obs`` by the
    same angle. Fitted by maximum likelihood on detected objects.

    Parameters
    ----------
    inputs
        Mapping from input name to a length-``N`` array.
    e_int, e_psf, e_obs
        Intrinsic, PSF and measured ellipticities, shape ``(N, 2)``, all in one
        spin-2 convention and ellipticity definition.
    key, weight, hidden, steps, batch_size, learning_rate
        As in `fit_measurement`.

    Returns
    -------
    Shapes
    """
    names = tuple(inputs)
    x = _stack(inputs, names)
    w = jnp.ones(x.shape[0], jnp.float32) if weight is None else jnp.asarray(weight, jnp.float32)
    mean, scale = _moments(x)
    xs = (x - mean) / scale
    e_int, e_psf, e_obs = (jnp.asarray(a) for a in (e_int, e_psf, e_obs))

    k_init, k_fit = jax.random.split(key)
    theta = (_init_mlp(k_init, (x.shape[1], *hidden, 3)), jnp.zeros(2))
    params, c = _adam(_shape_loss, theta, (xs, e_int, e_psf, e_obs, w), key=k_fit, steps=steps,
                      batch_size=batch_size, learning_rate=learning_rate)
    return Shapes(params=params, mean=mean, scale=scale, additive=c, input_names=names)


def lensed_ellipticity(
    e_int: Float[ArrayLike, "n 2"],
    gamma: Float[ArrayLike, "n 2"],
    kappa: Float[ArrayLike, " n"] | None = None,
) -> Float[Array, "n 2"]:
    """Compose intrinsic reduced shear ``e_int`` with lensing ``(gamma, kappa)``.

    Evaluates the exact reduced-shear Mobius composition
    ``(e_int + g) / (1 + conj(g) * e_int)`` where ``g = gamma / (1 - kappa)``.
    Differentiable with respect to ``e_int``, ``gamma``, and ``kappa``.
    """
    e = jnp.asarray(e_int)
    g = jnp.asarray(gamma, dtype=e.dtype)
    if kappa is not None:
        g = g / (1.0 - jnp.asarray(kappa, dtype=e.dtype))[:, None]
    e1, e2 = e[:, 0], e[:, 1]
    g1, g2 = g[:, 0], g[:, 1]
    nr, ni = e1 + g1, e2 + g2
    dr, di = 1.0 + g1 * e1 + g2 * e2, g1 * e2 - g2 * e1
    d2 = dr * dr + di * di
    return jnp.stack([(nr * dr + ni * di) / d2, (ni * dr - nr * di) / d2], axis=-1)


# @sc [decision:observe_and_transfer.transfer_emulator_architecture,label:invariant] transfer-response-pair-weighting
# Weight 1-pair rows 0.5 and 2-pair rows 1.0 during shear-response regression to avoid 4-arm intersection selection bias.
def fit_shear_response(
    inputs: Mapping[str, jax.Array],
    e_plus: jax.Array,
    e_minus: jax.Array,
    *,
    step: float,
    key: jax.Array,
    selection: float = 0.0,
    weight: jax.Array | None = None,
    hidden: Sequence[int] = (16,),
    steps: int = 20_000,
    batch_size: int = 8192,
    learning_rate: float = 2e-3,
    weight_decay: float = 3e-3,
) -> ShearResponse:
    """Fit the per-object shear response ``R(inputs)`` from paired sheared arms.

    The finite-difference response of each object is computed per component
    ``(e1(+) - e1(-)) / (2 * step)`` and ``(e2(+) - e2(-)) / (2 * step)`` and
    averaged over whichever component pair(s) are finite (weighting rows with
    one valid pair by 0.5 and two valid pairs by 1.0, so the weighted mean
    matches the two-arm pair average without four-arm intersection bias). A
    weight-decayed network regression on the inputs returns its conditional
    mean; weight decay acts on weight matrices only, leaving the final bias
    unpenalised so the weighted sample mean is unbiased.

    Parameters
    ----------
    inputs
        Mapping from input name to a length-``N`` array.
    e_plus, e_minus
        Shape ``(N, 2)``: column 0 from the arms sheared by ``(+step, 0)`` and
        ``(-step, 0)``, column 1 from the arms sheared by ``(0, +step)`` and
        ``(0, -step)``. Entries may be ``NaN`` when one component pair is missing.
    step
        Applied shear in each arm (``0.01`` for metadetect).
    selection
        Constant selection response ``R_sel`` of the catalogue mean shear,
        measured by the caller from the arms' catalogue-level means.
    key, weight, hidden, steps, batch_size, learning_rate
        As in `fit_measurement`.
    weight_decay
        L2 regularisation strength on the MLP weight matrices (not biases).

    Returns
    -------
    ShearResponse
    """
    names = tuple(inputs)
    x = _stack(inputs, names)
    diff = jnp.asarray(e_plus, dtype=jnp.float32) - jnp.asarray(e_minus, dtype=jnp.float32)
    ok = jnp.isfinite(diff)
    count = jnp.sum(ok, axis=1)
    r = jnp.sum(jnp.where(ok, diff, 0.0), axis=1) / (2.0 * step * jnp.maximum(count, 1))
    w_base = jnp.ones(x.shape[0], jnp.float32) if weight is None else jnp.asarray(weight, jnp.float32)
    w = w_base * (0.5 * count).astype(jnp.float32)
    keep = count > 0
    x, r, w = x[keep], r[keep], w[keep]
    mean, scale = _moments(x)
    xs = (x - mean) / scale

    k_init, k_fit = jax.random.split(key)
    params = _init_mlp(k_init, (x.shape[1], *hidden, 1))
    w_last, b_last = params[-1]
    r_mean = jnp.sum(w * r) / jnp.sum(w)
    params = [*params[:-1], (w_last, b_last + r_mean)]
    loss = partial(_response_loss, weight_decay=float(weight_decay))
    params = _adam(loss, params, (xs, r, w), key=k_fit, steps=steps,
                   batch_size=batch_size, learning_rate=learning_rate)
    return ShearResponse(params=params, mean=mean, scale=scale,
                         selection=jnp.asarray(selection, jnp.float32), input_names=names)


def fit_shear_selection(
    detection: Detection,
    shapes: Shapes,
    response: ShearResponse,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    e_int: Float[ArrayLike, "n 2"],
    e_psf: Float[ArrayLike, "n 2"],
    selected_plus: Bool[ArrayLike, "n 2"],
    selected_minus: Bool[ArrayLike, "n 2"],
    e_plus: Float[ArrayLike, "n 2"],
    e_minus: Float[ArrayLike, "n 2"],
    *,
    step: float,
    key: Array,
    n_mc: int = 16,
) -> Detection:
    """Calibrate the ellipticity-squared slope of a `Detection` layer on paired sheared arms.

    Fits ``(beta, delta)`` in
    ``logit(x, e) = a * mlp(x) + b + delta + beta * (|e|^2 - e_sq_ref)``
    by solving two exact moment equations with damped Newton iterations so that:

    1. The emulator's paired-arm selection response ``R_sel`` matches the
       oracle's paired-arm ``R_sel`` on the training arms.
    2. The expected selection fraction ``E[p(x, e)]`` matches the observed
       selection fraction on the training arms.

    At observe time, ``e`` depends on ``gamma`` through ``response``, so
    ``weight`` depends smoothly on ``gamma`` and selection response follows
    from autodiff for any cut in ``cond["selection"]``.
    """
    sel_p = np.asarray(selected_plus, dtype=bool)
    sel_m = np.asarray(selected_minus, dtype=bool)
    ep = np.asarray(e_plus, dtype=np.float64)
    em = np.asarray(e_minus, dtype=np.float64)

    r_sels = []
    fracs = []
    for c in (0, 1):
        okp = sel_p[:, c] & np.isfinite(ep[:, c])
        okm = sel_m[:, c] & np.isfinite(em[:, c])
        both = okp & okm
        rt = (float(ep[okp, c].mean()) - float(em[okm, c].mean())) / (2.0 * step)
        rg = float(np.mean(ep[both, c] - em[both, c])) / (2.0 * step)
        r_sels.append(rt - rg)
        fracs.append(0.5 * (float(okp.mean()) + float(okm.mean())))
    r_sel_target = 0.5 * (r_sels[0] + r_sels[1])
    frac_target = 0.5 * (fracs[0] + fracs[1])

    xd = (_stack(inputs, detection.input_names) - detection.mean) / detection.scale
    l0 = (detection.calibration[0] * _mlp(detection.params, xd)[:, 0] + detection.calibration[1]).astype(jnp.float64)

    xsh = (_stack(inputs, shapes.input_names) - shapes.mean) / shapes.scale
    a_c, alpha_c, log_sig = _shape_coefficients(shapes.params, xsh)
    e_int_64 = jnp.asarray(e_int, dtype=jnp.float64)
    e_psf_64 = jnp.asarray(e_psf, dtype=jnp.float64)
    mu0 = a_c.astype(jnp.float64)[:, None] * e_int_64 + alpha_c.astype(jnp.float64)[:, None] * e_psf_64 + shapes.additive.astype(jnp.float64)
    sig = jnp.exp(log_sig.astype(jnp.float64))

    xr = (_stack(inputs, response.input_names) - response.mean) / response.scale
    r_val = _mlp(response.params, xr)[:, 0].astype(jnp.float64)

    half_mc = max(int(n_mc) // 2, 1)
    z_half = jax.random.normal(key, (l0.shape[0], half_mc, 2), dtype=jnp.float64)
    z_mc = jnp.concatenate([z_half, -z_half], axis=1)
    e0_mc = mu0[:, None, :] + sig[:, None, None] * z_mc
    e_sq_0 = jnp.sum(e0_mc ** 2, axis=-1)
    e_sq_ref = float(jnp.mean(e_sq_0))

    dr = (float(step) * r_val)[:, None]
    e0_1, e0_2 = e0_mc[:, :, 0], e0_mc[:, :, 1]
    e1p, e1m = e0_1 + dr, e0_1 - dr
    e2p, e2m = e0_2 + dr, e0_2 - dr
    q0 = e_sq_0 - e_sq_ref
    q1p, q1m = e1p ** 2 + e0_2 ** 2 - e_sq_ref, e1m ** 2 + e0_2 ** 2 - e_sq_ref
    q2p, q2m = e0_1 ** 2 + e2p ** 2 - e_sq_ref, e0_1 ** 2 + e2m ** 2 - e_sq_ref
    l0_col = l0[:, None]

    def residuals(bd: jax.Array) -> jax.Array:
        beta, delta = bd[0], bd[1]
        p0 = jax.nn.sigmoid(l0_col + delta + beta * q0)
        p1p = jax.nn.sigmoid(l0_col + delta + beta * q1p)
        p1m = jax.nn.sigmoid(l0_col + delta + beta * q1m)
        p2p = jax.nn.sigmoid(l0_col + delta + beta * q2p)
        p2m = jax.nn.sigmoid(l0_col + delta + beta * q2m)
        rt1 = (jnp.sum(p1p * e1p) / jnp.sum(p1p) - jnp.sum(p1m * e1m) / jnp.sum(p1m)) / (2.0 * step)
        wb1 = 0.5 * (p1p + p1m)
        rg1 = jnp.sum(wb1 * (e1p - e1m)) / (jnp.sum(wb1) * 2.0 * step)
        rt2 = (jnp.sum(p2p * e2p) / jnp.sum(p2p) - jnp.sum(p2m * e2m) / jnp.sum(p2m)) / (2.0 * step)
        wb2 = 0.5 * (p2p + p2m)
        rg2 = jnp.sum(wb2 * (e2p - e2m)) / (jnp.sum(wb2) * 2.0 * step)
        return jnp.array([0.5 * ((rt1 - rg1) + (rt2 - rg2)) - r_sel_target, jnp.mean(p0) - frac_target])

    res_fn = jax.jit(residuals)
    jac_fn = jax.jit(jax.jacfwd(residuals))
    bd = jnp.array([0.0, 0.0], dtype=jnp.float64)
    for _ in range(25):
        rv = res_fn(bd)
        if float(jnp.max(jnp.abs(rv))) < 1e-8:
            break
        J = jac_fn(bd)
        upd = jnp.linalg.solve(J + 1e-9 * jnp.eye(2, dtype=jnp.float64), rv)
        upd = jnp.array([jnp.clip(upd[0], -2.5, 2.5), jnp.clip(upd[1], -1.0, 1.0)])
        bd = bd - upd

    slope = jnp.array([bd[0], e_sq_ref, bd[1]], dtype=detection.calibration.dtype)
    return Detection(
        params=detection.params,
        mean=detection.mean,
        scale=detection.scale,
        calibration=detection.calibration,
        input_names=detection.input_names,
        ellipticity_slope=slope,
    )


def _lensing_inputs(
    inputs: Mapping[str, jax.Array],
    kappa: jax.Array,
    shear_u: jax.Array,
    e_abs: jax.Array,
) -> dict[str, jax.Array]:
    """Apply convergence ``kappa`` and radial shear tangent ``shear_u`` to emulator inputs."""
    mu = (1.0 - kappa) ** (-2.0)
    dm = -2.5 * jnp.log10(mu)
    shear_t = 1.0 + shear_u * (4.0 * e_abs / (1.0 + e_abs**2))
    out: dict[str, jax.Array] = {}
    for k, v in inputs.items():
        if k == "mag" or k.startswith("mag_"):
            out[k] = v + dm
        elif k.startswith("margin_"):
            out[k] = v - dm
        elif k == "e_abs":
            out[k] = v + shear_u * (1.0 - v**2)
        elif k == "size":
            out[k] = jnp.arcsinh(jnp.sinh(v) * mu * shear_t)
        elif k == "hlr":
            out[k] = v * jnp.sqrt(mu * shear_t)
        elif k == "blend_flux":
            out[k] = jnp.log10(1.0 + (10.0**v - 1.0) / mu)
        elif k == "blend_dmag":
            out[k] = jnp.where(v < 10.0, v - dm, v)
        else:
            out[k] = v
    return out


def fit_shear_coupling(
    measurement: Measurement,
    shapes: Shapes,
    response: ShearResponse,
    inputs: Mapping[str, jax.Array],
    *,
    e_plus: jax.Array,
    e_minus: jax.Array,
    y_plus: Mapping[str, jax.Array] | None = None,
    y_minus: Mapping[str, jax.Array] | None = None,
    y_obs: Mapping[str, jax.Array] | None = None,
    step: float,
    key: jax.Array,
    weight: jax.Array | None = None,
    lensing_fn: Callable[..., dict[str, jax.Array]] | None = None,
    hidden: Sequence[int] = (32, 32),
    steps: int = 20_000,
    batch_size: int = 8192,
    learning_rate: float = 2e-3,
    obs_weight_decay: float = 3e-5,
    resp_weight_decay: float = 1e-4,
    huber_delta: float | None = 2.0,
    chunk_size: int = 32_768,
) -> ShearCoupling:
    """Fit residual observable-shear shifts and response-residual slopes from paired sheared arms.

    Parameters
    ----------
    measurement, shapes, response
        Fitted `Measurement`, `Shapes`, and `ShearResponse` layers.
    inputs
        Mapping from input name to length-``N`` array on detected training rows.
    e_plus, e_minus
        Sheared-arm ellipticities, shape ``(N, 2)`` (columns for components 1 and 2);
        entries may be ``NaN`` when one component pair is absent.
    y_plus, y_minus
        Optional mappings from measured output name to sheared-arm values of shape
        ``(N, 2)`` in the same transformed units as ``measurement`` (for example
        ``"log_s2n"`` and ``"log_T_ratio"``). Fits ``obs_params`` to the residual
        ``E[0.5 * (dy_k/dgamma) . e_obs | x] - xi_geom_k(x)``.
    y_obs
        Optional mapping from measured output name to length-``N`` noshear measured
        values in ``measurement`` units. Fits ``resp_params`` so
        ``R_gamma(x, y) = R_0(x) + c_R(x) . (y - E[y | x])``.
    step
        Applied shear per arm.
    key
        JAX PRNG key.
    weight
        Optional length-``N`` sample weights (for example ``1 / N_inj``).
    lensing_fn
        Optional custom lensing transform ``lensing_fn(inputs, kappa, shear_u, e_abs)``.
    hidden, steps, batch_size, learning_rate
        MLP architecture and Adam settings.
    obs_weight_decay, resp_weight_decay
        L2 regularisation on MLP weight matrices.
    huber_delta
        Optional Huber transition scale (default ``2.0``) limiting leverage from
        boundary coordinate singularities; ``None`` uses exact weighted MSE.
    chunk_size
        Rows evaluated per chunk when computing baseline MDN means and geometric JVPs.
    """
    if y_plus is None and y_obs is None:
        raise ValueError("At least one of (y_plus, y_minus) or y_obs must be provided.")

    names = tuple(inputs)
    x_np = np.stack([np.asarray(inputs[n], dtype=np.float32) for n in names], axis=-1)
    n_tot = x_np.shape[0]
    w_base = np.ones(n_tot, dtype=np.float64) if weight is None else np.asarray(weight, dtype=np.float64)
    mean_np = np.mean(x_np, axis=0).astype(np.float32)
    scale_np = np.maximum(np.std(x_np, axis=0), 1e-6).astype(np.float32)
    xs_np = ((x_np - mean_np) / scale_np).astype(np.float32)

    ep = np.asarray(e_plus, dtype=np.float64)
    em = np.asarray(e_minus, dtype=np.float64)
    ok_e = np.isfinite(ep) & np.isfinite(em)
    k_obs, k_resp = jax.random.split(key, 2)

    obs_params: Params | None = None
    obs_names: tuple[str, ...] = ()
    if y_plus is not None:
        if y_minus is None or tuple(y_plus) != tuple(y_minus):
            raise ValueError("y_plus and y_minus must share the same output keys.")
        obs_names = tuple(y_plus)
        k_o = len(obs_names)
        # Per-object paired-arm observable-shear coupling xi_k = 0.5 * sum_c (dy_k/dgamma_c) * e_c
        xi_obs = np.zeros((n_tot, k_o), dtype=np.float64)
        valid_any = np.ones((n_tot, 2), dtype=bool) & ok_e
        for name in obs_names:
            valid_any &= np.isfinite(np.asarray(y_plus[name])) & np.isfinite(np.asarray(y_minus[name]))
        cnt_o = np.sum(valid_any, axis=1)
        keep_o = cnt_o > 0
        e_mid = np.where(valid_any, 0.5 * (ep + em), 0.0)
        for j, name in enumerate(obs_names):
            yp = np.asarray(y_plus[name], dtype=np.float64)
            ym = np.asarray(y_minus[name], dtype=np.float64)
            dy = np.where(valid_any, (yp - ym) / (2.0 * step), 0.0)
            xi_obs[:, j] = np.sum(dy * e_mid, axis=1) / np.maximum(cnt_o, 1)

        # Compute geometric JVP xi_geom(x) on keep_o in chunks
        idx_o = np.flatnonzero(keep_o)
        xi_geom = np.empty((len(idx_o), k_o), dtype=np.float64)
        lfn = _lensing_inputs if lensing_fn is None else lensing_fn

        @jax.jit
        def _geom_chunk(inp_c):
            xsh = (_stack(inp_c, shapes.input_names) - shapes.mean) / shapes.scale
            a_c, _, _ = _shape_coefficients(shapes.params, xsh)
            ea = jnp.asarray(inp_c["e_abs"], dtype=a_c.dtype) if "e_abs" in inp_c else jnp.zeros_like(a_c)

            def _mu_mean(s):
                inl = lfn(inp_c, jnp.asarray(0.0, dtype=a_c.dtype), s, ea)
                wm, mum, _ = _sub_gaussian(measurement, inl, obs_names)
                return jnp.sum(wm[..., None] * mum, axis=1)

            _, dmu = jax.jvp(_mu_mean, (jnp.asarray(0.0, dtype=a_c.dtype),), (jnp.asarray(1.0, dtype=a_c.dtype),))
            return 0.5 * dmu * (a_c * ea)[:, None]

        for s in range(0, len(idx_o), chunk_size):
            e = min(s + chunk_size, len(idx_o))
            sl = idx_o[s:e]
            inp_c = {k: jnp.asarray(inputs[k][sl], dtype=jnp.float32) for k in names}
            xi_geom[s:e] = np.asarray(_geom_chunk(inp_c), dtype=np.float64)

        dxi_target = (xi_obs[idx_o] - xi_geom).astype(np.float32)
        w_o = (w_base[idx_o] * (0.5 * cnt_o[idx_o])).astype(np.float32)
        ki, kf = jax.random.split(k_obs)
        p_init = _init_mlp(ki, (x_np.shape[1], *hidden, k_o))
        w_last, b_last = p_init[-1]
        p_init = [*p_init[:-1], (w_last * 0.1, b_last)]
        loss_o = partial(_huber_vec_loss, delta=huber_delta, weight_decay=float(obs_weight_decay))
        obs_params = _adam(
            loss_o, p_init, (xs_np[idx_o], dxi_target, w_o),
            key=kf, steps=steps, batch_size=batch_size, learning_rate=learning_rate,
        )

    resp_params: Params | None = None
    resp_names: tuple[str, ...] = ()
    if y_obs is not None:
        resp_names = tuple(y_obs)
        k_r = len(resp_names)
        cnt_r = np.sum(ok_e, axis=1)
        keep_r = cnt_r > 0
        for name in resp_names:
            keep_r &= np.isfinite(np.asarray(y_obs[name]))
        idx_r = np.flatnonzero(keep_r)
        diff_e = np.where(ok_e[idx_r], ep[idx_r] - em[idx_r], 0.0)
        r_obs = np.sum(diff_e, axis=1) / (2.0 * step * cnt_r[idx_r])
        y_mat = np.stack([np.asarray(y_obs[name], dtype=np.float64)[idx_r] for name in resp_names], axis=-1)

        r0_arr = np.empty(len(idx_r), dtype=np.float64)
        ybar_arr = np.empty((len(idx_r), k_r), dtype=np.float64)

        @jax.jit
        def _base_chunk(inp_c):
            xr = (_stack(inp_c, response.input_names) - response.mean) / response.scale
            r0 = _mlp(response.params, xr)[:, 0]
            wm, mum, _ = _sub_gaussian(measurement, inp_c, resp_names)
            yb = jnp.sum(wm[..., None] * mum, axis=1)
            return r0, yb

        for s in range(0, len(idx_r), chunk_size):
            e = min(s + chunk_size, len(idx_r))
            sl = idx_r[s:e]
            inp_c = {k: jnp.asarray(inputs[k][sl], dtype=jnp.float32) for k in names}
            r0_c, yb_c = _base_chunk(inp_c)
            r0_arr[s:e] = np.asarray(r0_c, dtype=np.float64)
            ybar_arr[s:e] = np.asarray(yb_c, dtype=np.float64)

        dr_target = (r_obs - r0_arr).astype(np.float32)
        dy_feat = (y_mat - ybar_arr).astype(np.float32)
        w_r = (w_base[idx_r] * (0.5 * cnt_r[idx_r])).astype(np.float32)
        ki, kf = jax.random.split(k_resp)
        p_init = _init_mlp(ki, (x_np.shape[1], *hidden, k_r))
        w_last, b_last = p_init[-1]
        p_init = [*p_init[:-1], (w_last * 0.05, b_last)]
        loss_r = partial(_response_slope_loss, delta=huber_delta, weight_decay=float(resp_weight_decay))
        resp_params = _adam(
            loss_r, p_init, (xs_np[idx_r], dy_feat, dr_target, w_r),
            key=kf, steps=steps, batch_size=batch_size, learning_rate=learning_rate,
        )

    return ShearCoupling(
        mean=jnp.asarray(mean_np, dtype=jnp.float32),
        scale=jnp.asarray(scale_np, dtype=jnp.float32),
        input_names=names,
        obs_params=obs_params,
        obs_output_names=obs_names,
        resp_params=resp_params,
        resp_output_names=resp_names,
    )


def sample_shapes(
    shapes: Shapes,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    e_int: Float[ArrayLike, " n 2"],
    e_psf: Float[ArrayLike, " n 2"],
    z_shapes: Float[ArrayLike, " n 2"],
    *,
    response: ShearResponse | None = None,
    gamma: Float[ArrayLike, " n 2"] | None = None,
) -> Float[Array, " n 2"]:
    """Map explicit unit-normal noise to measured ellipticities ``e_obs = A e_int + R gamma + alpha e_psf + c + sigma n``.

    Parameters
    ----------
    shapes
        Fitted `Shapes`.
    inputs
        Mapping from input name to a length-``N`` array.
    e_int, e_psf
        Intrinsic and PSF ellipticities, shape ``(N, 2)``.
    z_shapes
        Unit-normal noise ``n``, shape ``(N, 2)``.
    response, gamma
        Fitted `ShearResponse` and the true reduced shear at each object, shape
        ``(N, 2)``; both or neither.

    Returns
    -------
    jax.Array
        Measured ellipticities, shape ``(N, 2)``, in the convention of the inputs.
        Differentiable with respect to inputs, ellipticities, shear and ``z_shapes``.
    """
    xs = (_stack(inputs, shapes.input_names) - shapes.mean) / shapes.scale
    a, alpha, log_sigma = _shape_coefficients(shapes.params, xs)
    e = a[:, None] * jnp.asarray(e_int) + alpha[:, None] * jnp.asarray(e_psf) + shapes.additive
    e = e + jnp.exp(log_sigma)[:, None] * jnp.asarray(z_shapes, dtype=e.dtype)
    if response is not None:
        xr = (_stack(inputs, response.input_names) - response.mean) / response.scale
        e = e + _mlp(response.params, xr)[:, :1] * jnp.asarray(gamma)
    return e


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def draw_latents(
    key: Array,
    model: TransferModel,
    n: int,
    *,
    dtype: Any = jnp.float32,
) -> dict[str, Array]:
    """Draw the explicit latent arrays consumed by `apply` and `emulated.observe`.

    Returns a dictionary containing ``u_det`` (uniform on ``[0, 1)``, shape
    ``(N,)``), ``u_meas`` and ``z_meas`` (when ``model.measurement`` is set),
    and ``z_shape`` (when ``model.shapes`` is set).
    """
    k_det, k_u, k_z, k_s = jax.random.split(key, 4)
    latents: dict[str, Array] = {"u_det": jax.random.uniform(k_det, (n,), dtype=dtype)}
    if model.measurement is not None:
        k_out = len(model.measurement.output_names)
        latents["u_meas"] = jax.random.uniform(k_u, (n,), dtype=dtype)
        latents["z_meas"] = jax.random.normal(k_z, (n, k_out), dtype=dtype)
    if model.shapes is not None:
        latents["z_shape"] = jax.random.normal(k_s, (n, 2), dtype=dtype)
    return latents


def apply(
    model: TransferModel,
    inputs: Mapping[str, Float[ArrayLike, " n"]],
    latents: Mapping[str, ArrayLike] | None = None,
    *,
    selection: Literal["sample", "expected"] = "sample",
    e_int: Float[ArrayLike, " n 2"] | None = None,
    e_psf: Float[ArrayLike, " n 2"] | None = None,
    gamma: Float[ArrayLike, " n 2"] | None = None,
    chunk_size: int = 65_536,
) -> dict[str, Array]:
    """Transfer a truth catalogue to a measured one using explicit latents.

    Objects are processed ``chunk_size`` at a time under `jax.lax.map`, so
    peak memory is set by the chunk, not by ``N``, and draws are independent
    of ``chunk_size``.

    Parameters
    ----------
    model
        Fitted `TransferModel`.
    inputs
        Mapping from input name to a length-``N`` array; must contain every
        column the fitted layers use.
    latents
        Explicit latent arrays (see `draw_latents`): ``u_det`` ``(N,)`` uniform
        on ``[0, 1)`` when ``selection="sample"``, ``u_meas`` ``(N,)`` uniform
        and ``z_meas`` ``(N, K)`` normal when ``model.measurement`` is set,
        and ``z_shape`` ``(N, 2)`` normal when ``model.shapes`` is set.
    selection
        ``"sample"`` applies a hard Bernoulli detection ``u_det < p_det``
        (``weight`` is 0 or 1); ``"expected"`` keeps every object with
        ``weight = p_det``, so weighted catalogue statistics are smooth and
        differentiable.
    e_int, e_psf, gamma
        Intrinsic and PSF ellipticities and true reduced shear, shape ``(N, 2)``,
        needed when the model has a shape layer.
    chunk_size
        Objects evaluated together.

    Returns
    -------
    dict
        ``p_det`` and ``weight`` (length ``N``), every measured output by name,
        and ``e`` (shape ``(N, 2)``) when the model has a shape layer.
        Measured quantities are evaluated for every object; undetected rows
        carry ``weight = 0`` under ``"sample"``.
    """
    lat = {} if latents is None else latents
    columns: dict[str, Any] = dict(inputs)
    if selection == "sample":
        columns["_u_det"] = lat["u_det"]
    if model.measurement is not None:
        columns["_u_meas"] = lat["u_meas"]
        columns["_z_meas"] = lat["z_meas"]
    if model.shapes is not None:
        columns["_e_int"] = e_int
        columns["_e_psf"] = e_psf
        columns["_z_shape"] = lat["z_shape"]
        if model.response is not None:
            columns["_gamma"] = gamma

    n = jnp.asarray(next(iter(inputs.values()))).shape[0]
    size = min(chunk_size, n)
    n_chunks = -(-n // size)
    pad = n_chunks * size - n

    def chunked(a):
        a = jnp.asarray(a)
        a = jnp.concatenate([a, jnp.repeat(a[-1:], pad, axis=0)]) if pad else a
        return a.reshape(n_chunks, size, *a.shape[1:])

    def one_chunk(cols):
        out: dict[str, Array] = {}
        if model.shapes is not None:
            out["e"] = sample_shapes(
                model.shapes,
                cols,
                cols["_e_int"],
                cols["_e_psf"],
                cols["_z_shape"],
                response=model.response,
                gamma=cols.get("_gamma"),
            )
        p_det = detection_probability(model.detection, cols, e=out.get("e"))
        weight = (cols["_u_det"] < p_det).astype(p_det.dtype) if selection == "sample" else p_det
        out["p_det"] = p_det
        out["weight"] = weight
        if model.measurement is not None:
            out.update(sample_measurement(model.measurement, cols, cols["_u_meas"], cols["_z_meas"]))
        return out

    if n_chunks == 1:
        return one_chunk({k: jnp.asarray(v) for k, v in columns.items()})
    out = jax.lax.map(one_chunk, {k: chunked(v) for k, v in columns.items()})
    return {k: v.reshape(n_chunks * size, *v.shape[2:])[:n] for k, v in out.items()}


def observer(
    model: TransferModel,
    features: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, ArrayLike]],
) -> Callable[[Mapping[str, Any], Mapping[str, Any], Mapping[str, ArrayLike] | None], dict[str, Array]]:
    """Wrap a fitted model as an observer ``observe(c, cond, latents)`` for `narcissus.observe.selection`.

    Parameters
    ----------
    model
        Fitted `TransferModel`; its shape layers, if any, are not used.
    features
        ``features(c, cond) -> inputs``: builds the model's named input columns,
        each of shape ``(N,)``, from a population's truth catalogue ``c``
        (arrays with leading dimension ``N``) and one pixel's conditions
        ``cond`` (scalars or per-band vectors). Derived inputs such as depth
        margins, and blending features from per-pixel neighbour summaries, are
        built here, in JAX.

    Returns
    -------
    callable
        ``observe(c, cond, latents)`` returning the model inputs together
        with `apply`'s outputs for ``selection="expected"``: ``p_det``,
        ``weight = p_det`` and every measured output, each of shape ``(N,)``,
        so a cut can combine measured and true quantities. Pure JAX, safe
        under ``jit``, ``vmap`` and ``lax.map``, and differentiable as `apply`.
    """
    photometry = TransferModel(model.detection, model.measurement)

    def observe(c, cond, latents=None):
        inputs = features(c, cond)
        return {**inputs, **apply(photometry, inputs, latents, selection="expected")}

    return observe


# ---------------------------------------------------------------------------
# Local blending features
# ---------------------------------------------------------------------------


# @sc [decision:observe_and_transfer.transfer_emulator_architecture]
def neighbour_features(
    ra: np.ndarray,
    dec: np.ndarray,
    mag: np.ndarray,
    neighbour_ra: np.ndarray,
    neighbour_dec: np.ndarray,
    neighbour_mag: np.ndarray,
    *,
    radius_arcsec: float = 5.0,
    exclude_arcsec: float = 0.0,
) -> dict[str, np.ndarray]:
    """Local-blending features of each object from a catalogue of neighbours.

    For every object, neighbours within ``radius_arcsec`` (and beyond
    ``exclude_arcsec``, to skip the object itself when it is in the
    neighbour catalogue) are summarised by:

    - ``blend_flux``: ``log10(1 + F_nb / F)``, with ``F_nb`` the summed flux of
      the neighbours weighted by ``exp(-d^2 / (2 (radius/2)^2))`` and ``F`` the
      object's own flux (fluxes from magnitudes, ``10^(-0.4 m)``).
    - ``blend_dmag``: magnitude of the brightest neighbour minus the object's
      magnitude (``+10`` when there is none).
    - ``blend_dist``: distance to that brightest neighbour in arcsec
      (``radius_arcsec`` when there is none).

    Parameters
    ----------
    ra, dec, mag
        Objects: positions in degrees and a magnitude, length ``N``.
    neighbour_ra, neighbour_dec, neighbour_mag
        Neighbour catalogue in the same band.
    radius_arcsec, exclude_arcsec
        Search radius and self-exclusion radius.

    Returns
    -------
    dict
        ``blend_flux``, ``blend_dmag``, ``blend_dist``, each length ``N``.
        Not differentiable (the neighbour search is discrete).
    """
    from scipy.spatial import cKDTree

    def unit(r, d):
        r, d = np.radians(r), np.radians(d)
        return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])

    tree = cKDTree(unit(neighbour_ra, neighbour_dec))
    chord = 2 * np.sin(np.radians(radius_arcsec / 3600) / 2)
    pairs = tree.query_ball_point(unit(ra, dec), chord, return_sorted=False)
    counts = np.fromiter((len(p) for p in pairs), np.int64, len(pairs))
    obj = np.repeat(np.arange(len(pairs)), counts)
    nb = np.concatenate([np.asarray(p, np.int64) for p in pairs]) if counts.sum() else np.zeros(0, np.int64)
    v_obj = unit(ra[obj], dec[obj])
    v_nb = unit(neighbour_ra[nb], neighbour_dec[nb])
    dist = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(v_obj - v_nb, axis=1) / 2, 0, 1))) * 3600
    keep = dist > exclude_arcsec
    obj, nb, dist = obj[keep], nb[keep], dist[keep]

    sigma = radius_arcsec / 2
    flux_nb = 10 ** (-0.4 * neighbour_mag[nb]) * np.exp(-0.5 * (dist / sigma) ** 2)
    total = np.bincount(obj, flux_nb, minlength=len(ra))
    blend_flux = np.log10(1 + total / 10 ** (-0.4 * np.asarray(mag)))

    blend_dmag = np.full(len(ra), 10.0)
    blend_dist = np.full(len(ra), float(radius_arcsec))
    order = np.lexsort((neighbour_mag[nb], obj))
    first = np.ones(len(order), bool)
    first[1:] = obj[order][1:] != obj[order][:-1]
    sel = order[first]
    blend_dmag[obj[sel]] = neighbour_mag[nb[sel]] - np.asarray(mag)[obj[sel]]
    blend_dist[obj[sel]] = dist[sel]
    return {"blend_flux": blend_flux, "blend_dmag": blend_dmag, "blend_dist": blend_dist}


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def save(model: TransferModel, path: str | Path) -> None:
    """Write a fitted model to a pickle-free ``.npz`` file (arrays plus JSON metadata)."""
    leaves, _ = jax.tree_util.tree_flatten(model)
    meta = {
        "layers": {
            name: _layer_meta(getattr(model, name))
            for name in ("detection", "measurement", "shapes", "response", "coupling")
            if getattr(model, name) is not None
        }
    }
    np.savez(path, meta=np.array(json.dumps(meta)), **{f"leaf_{i:04d}": np.asarray(a) for i, a in enumerate(leaves)})


def load(path: str | Path) -> TransferModel:
    """Read a model written by `save`."""
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    leaves = [jnp.asarray(data[f"leaf_{i:04d}"]) for i in range(len(data.files) - 1)]
    skeleton = TransferModel(**{name: _layer_skeleton(name, m) for name, m in meta["layers"].items()})
    _, treedef = jax.tree_util.tree_flatten(skeleton)
    return jax.tree_util.tree_unflatten(treedef, leaves)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _stack(columns: Mapping[str, jax.Array], names: Sequence[str]) -> jax.Array:
    x = jnp.stack([jnp.asarray(columns[n]) for n in names], axis=-1)
    return x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)


def _moments(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    mean = jnp.mean(x, axis=0)
    return mean, jnp.maximum(jnp.std(x, axis=0), 1e-6)


def _init_mlp(key: jax.Array, sizes: Sequence[int]) -> Params:
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        (jax.random.normal(k, (m, n), jnp.float32) * math.sqrt(1.0 / m), jnp.zeros(n, jnp.float32))
        for k, m, n in zip(keys, sizes[:-1], sizes[1:])
    ]


def _mlp(params: Params, x: jax.Array) -> jax.Array:
    for w, b in params[:-1]:
        x = jax.nn.silu(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def _bce(logit: jax.Array, y: jax.Array) -> jax.Array:
    return jax.nn.softplus(logit) - y * logit


@jax.jit
def _platt_step(ab, logit, y, w):
    """One Newton step of the weighted Platt recalibration ``logit' = a logit + b``."""

    def cal_loss(ab):
        return jnp.sum(w * _bce(ab[0] * logit + ab[1], y)) / jnp.sum(w)

    return ab - jnp.linalg.solve(jax.hessian(cal_loss)(ab) + 1e-9 * jnp.eye(2), jax.grad(cal_loss)(ab))


def _mixture_params(params: Params, xs: jax.Array, n_components: int, n_out: int, *, precision: bool = True):
    """Mixture logits ``(N, C)``, means ``(N, C, K)`` and precision Cholesky factors ``(N, C, K, K)``.

    Each component's precision (inverse covariance) is ``L L^T`` with ``L``
    lower triangular and positive on the diagonal, so the log density needs
    only a matrix-vector product. With ``precision=False`` the packed lower
    triangles ``(N, C, K (K + 1) / 2)`` are returned instead of ``L``.
    """
    head = _mlp(params, xs)
    n = xs.shape[0]
    logits = head[:, :n_components]
    mu = head[:, n_components: n_components * (1 + n_out)].reshape(n, n_components, n_out)
    tri = head[:, n_components * (1 + n_out):].reshape(n, n_components, -1)
    return logits, mu, (_precision(tri, n_out) if precision else tri)


def _precision(tri: jax.Array, n_out: int) -> jax.Array:
    """Unpack lower triangles ``(..., K (K + 1) / 2)`` into Cholesky factors ``(..., K, K)``."""
    rows, cols = np.tril_indices(n_out)
    place = np.zeros((len(rows), n_out * n_out), np.float32)
    place[np.arange(len(rows)), rows * n_out + cols] = 1.0
    prec = (tri @ place.astype(tri.dtype)).reshape(*tri.shape[:-1], n_out, n_out)
    return jnp.where(np.eye(n_out, dtype=bool), jax.nn.softplus(prec) + 1e-3, prec)


def _mixture_log_prob(params: Params, xs: jax.Array, ys: jax.Array, n_components: int) -> jax.Array:
    n_out = ys.shape[1]
    logits, mu, prec = _mixture_params(params, xs, n_components, n_out)
    z = jnp.sum(prec * (ys[:, None, :] - mu)[..., :, None], axis=-2)
    log_det = jnp.sum(jnp.log(jnp.diagonal(prec, axis1=-2, axis2=-1)), axis=-1)
    comp = -0.5 * jnp.sum(z**2, axis=-1) + log_det - 0.5 * n_out * math.log(2 * math.pi)
    return jax.nn.logsumexp(jax.nn.log_softmax(logits, axis=-1) + comp, axis=-1)


def _solve_upper(prec: jax.Array, z: jax.Array) -> jax.Array:
    """Solve ``L^T x = z`` by back substitution, for ``L`` lower triangular ``(N, K, K)``."""
    n_out = z.shape[-1]
    x = [None] * n_out
    for i in reversed(range(n_out)):
        acc = z[..., i]
        for j in range(i + 1, n_out):
            acc = acc - prec[..., j, i] * x[j]
        x[i] = acc / prec[..., i, i]
    return jnp.stack(x, axis=-1)


def _shape_coefficients(params: Params, xs: jax.Array):
    out = _mlp(params, xs)
    return out[:, 0], out[:, 1], out[:, 2]


def _detection_loss(params, xb, yb, wb):
    return jnp.sum(wb * _bce(_mlp(params, xb)[:, 0], yb)) / jnp.sum(wb)


def _measurement_loss(params, xb, yb, wb):
    n_out = yb.shape[1]
    n_components = params[-1][1].shape[0] // (1 + n_out + n_out * (n_out + 1) // 2)
    return -jnp.sum(wb * _mixture_log_prob(params, xb, yb, n_components)) / jnp.sum(wb)


def _shape_loss(theta, xb, ei, ep, eo, wb):
    params, c = theta
    a, alpha, log_sigma = _shape_coefficients(params, xb)
    r = eo - a[:, None] * ei - alpha[:, None] * ep - c
    nll = 0.5 * jnp.sum(r**2, axis=1) * jnp.exp(-2 * log_sigma) + 2 * log_sigma
    return jnp.sum(wb * nll) / jnp.sum(wb)


def _huber(r: jax.Array, delta: float) -> jax.Array:
    abs_r = jnp.abs(r)
    return jnp.where(abs_r <= delta, 0.5 * r * r, delta * (abs_r - 0.5 * delta))


def _huber_vec_loss(params, xb, yb, wb, *, delta: float | None = None, weight_decay: float = 0.0):
    pred = _mlp(params, xb)
    diff = pred - yb
    per_elem = 0.5 * diff * diff if delta is None else _huber(diff, float(delta))
    err = jnp.mean(per_elem, axis=-1)
    loss = jnp.sum(wb * err) / jnp.sum(wb)
    if weight_decay == 0.0:
        return loss
    return loss + weight_decay * sum(jnp.sum(w * w) for w, _ in params)


def _response_slope_loss(params, xb, dyb, drb, wb, *, delta: float | None = None, weight_decay: float = 0.0):
    slopes = _mlp(params, xb)
    pred = jnp.sum(slopes * dyb, axis=-1)
    diff = pred - drb
    per_row = 0.5 * diff * diff if delta is None else _huber(diff, float(delta))
    loss = jnp.sum(wb * per_row) / jnp.sum(wb)
    if weight_decay == 0.0:
        return loss
    return loss + weight_decay * sum(jnp.sum(w * w) for w, _ in params)


def _response_loss(params, xb, rb, wb, *, weight_decay: float = 0.0):
    mse = jnp.sum(wb * (_mlp(params, xb)[:, 0] - rb) ** 2) / jnp.sum(wb)
    if weight_decay == 0.0:
        return mse
    return mse + weight_decay * sum(jnp.sum(w * w) for w, _ in params)


def _alias_table(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Walker-Vose alias table ``(prob, alias)`` built in float64 for exact O(1) weighted sampling."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    n = len(w)
    scaled = w * (n / np.sum(w))
    prob = np.empty(n, dtype=np.float32)
    alias = np.zeros(n, dtype=np.int32)
    small = np.flatnonzero(scaled < 1.0).tolist()
    large = np.flatnonzero(scaled >= 1.0).tolist()
    while small and large:
        s = small.pop()
        l = large.pop()
        prob[s] = scaled[s]
        alias[s] = l
        scaled[l] = (scaled[l] + scaled[s]) - 1.0
        if scaled[l] < 1.0:
            small.append(l)
        else:
            large.append(l)
    for idx in large:
        prob[idx] = 1.0
        alias[idx] = idx
    for idx in small:
        prob[idx] = 1.0
        alias[idx] = idx
    return prob, alias


def _adam(loss, params, data, *, key, steps, batch_size, learning_rate, chunk=500):
    """Minibatch Adam with a cosine-decayed learning rate; returns the final parameters.

    When the trailing sample-weight array spans more than a factor of 2, draws
    minibatches with probability proportional to weight via an O(1) Walker-Vose
    alias table and evaluates unit batch weights, keeping the exact weighted loss
    while preventing high-variance gradients under heavy inverse-injection weights.
    """
    batch_size = min(batch_size, data[0].shape[0])
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    state = (params, zeros, zeros)
    w_np = np.asarray(data[-1], dtype=np.float64)
    pos = w_np > 0
    use_alias = bool(np.any(pos) and (float(w_np[pos].max()) > 2.0 * float(w_np[pos].min()) or not np.all(pos)))
    if use_alias:
        prob, alias = _alias_table(w_np)
        prob_j = jnp.asarray(prob, dtype=jnp.float32)
        alias_j = jnp.asarray(alias, dtype=jnp.int32)
        data_feat = tuple(jnp.asarray(d) for d in data[:-1])
        w_dtype = jnp.asarray(data[-1]).dtype
        for start in range(0, steps, chunk):
            size = min(chunk, steps - start)
            keys = jax.random.split(jax.random.fold_in(key, start), size)
            state = _adam_chunk_alias(
                state, data_feat, prob_j, alias_j, keys, start,
                loss=loss, steps=steps, batch_size=batch_size, learning_rate=learning_rate, w_dtype=w_dtype,
            )
        return state[0]

    data = tuple(jnp.asarray(d) for d in data)
    for start in range(0, steps, chunk):
        size = min(chunk, steps - start)
        keys = jax.random.split(jax.random.fold_in(key, start), size)
        state = _adam_chunk(state, data, keys, start, loss=loss, steps=steps, batch_size=batch_size,
                            learning_rate=learning_rate)
    return state[0]


@partial(jax.jit, static_argnames=("loss", "steps", "batch_size", "learning_rate"))
def _adam_chunk(state, data, keys, t0, *, loss, steps, batch_size, learning_rate):
    n = data[0].shape[0]
    grad = jax.grad(loss)

    def body(state, inp):
        k, t = inp
        p, m, v = state
        idx = jax.random.randint(k, (batch_size,), 0, n)
        g = grad(p, *(d[idx] for d in data))
        lr = learning_rate * 0.5 * (1 + jnp.cos(jnp.pi * t / steps))
        m = jax.tree_util.tree_map(lambda a, b: (0.9 * a + 0.1 * b).astype(a.dtype), m, g)
        v = jax.tree_util.tree_map(lambda a, b: (0.999 * a + 0.001 * b * b).astype(a.dtype), v, g)
        c1, c2 = 1 - 0.9 ** (t + 1), 1 - 0.999 ** (t + 1)
        p = jax.tree_util.tree_map(
            lambda a, b, c: (a - lr * (b / c1) / (jnp.sqrt(c / c2) + 1e-8)).astype(a.dtype), p, m, v
        )
        return (p, m, v), None

    return jax.lax.scan(body, state, (keys, t0 + jnp.arange(keys.shape[0])))[0]


@partial(jax.jit, static_argnames=("loss", "steps", "batch_size", "learning_rate", "w_dtype"))
def _adam_chunk_alias(state, data_feat, prob, alias, keys, t0, *, loss, steps, batch_size, learning_rate, w_dtype):
    n = data_feat[0].shape[0]
    ones_w = jnp.ones((batch_size,), dtype=w_dtype)
    grad = jax.grad(loss)

    def body(state, inp):
        k, t = inp
        p, m, v = state
        ki, ku = jax.random.split(k)
        i = jax.random.randint(ki, (batch_size,), 0, n)
        u = jax.random.uniform(ku, (batch_size,), dtype=jnp.float32)
        idx = jnp.where(u < prob[i], i, alias[i])
        g = grad(p, *(d[idx] for d in data_feat), ones_w)
        lr = learning_rate * 0.5 * (1 + jnp.cos(jnp.pi * t / steps))
        m = jax.tree_util.tree_map(lambda a, b: (0.9 * a + 0.1 * b).astype(a.dtype), m, g)
        v = jax.tree_util.tree_map(lambda a, b: (0.999 * a + 0.001 * b * b).astype(a.dtype), v, g)
        c1, c2 = 1 - 0.9 ** (t + 1), 1 - 0.999 ** (t + 1)
        p = jax.tree_util.tree_map(
            lambda a, b, c: (a - lr * (b / c1) / (jnp.sqrt(c / c2) + 1e-8)).astype(a.dtype), p, m, v
        )
        return (p, m, v), None

    return jax.lax.scan(body, state, (keys, t0 + jnp.arange(keys.shape[0])))[0]


def _mlp_sizes(params: Params) -> list[int]:
    return [int(params[0][0].shape[0])] + [int(w.shape[1]) for w, _ in params]


def _layer_meta(layer) -> dict:
    if isinstance(layer, ShearCoupling):
        meta: dict[str, Any] = {
            "d_in": int(layer.mean.shape[0]),
            "input_names": list(layer.input_names),
            "obs_output_names": list(layer.obs_output_names),
            "resp_output_names": list(layer.resp_output_names),
        }
        if layer.obs_params is not None:
            meta["obs_sizes"] = _mlp_sizes(layer.obs_params)
        if layer.resp_params is not None:
            meta["resp_sizes"] = _mlp_sizes(layer.resp_params)
        return meta
    meta = {"sizes": _mlp_sizes(layer.params),
            "input_names": list(layer.input_names)}
    if isinstance(layer, Detection) and layer.ellipticity_slope is not None:
        meta["has_ellipticity_slope"] = True
    if isinstance(layer, Measurement):
        meta["n_components"] = layer.n_components
        meta["output_names"] = list(layer.output_names)
    return meta


def _layer_skeleton(name: str, meta: dict):
    if name == "coupling":
        d = jnp.zeros(meta["d_in"])
        obs_p = (
            [(jnp.zeros((m, n)), jnp.zeros(n)) for m, n in zip(meta["obs_sizes"][:-1], meta["obs_sizes"][1:])]
            if "obs_sizes" in meta
            else None
        )
        resp_p = (
            [(jnp.zeros((m, n)), jnp.zeros(n)) for m, n in zip(meta["resp_sizes"][:-1], meta["resp_sizes"][1:])]
            if "resp_sizes" in meta
            else None
        )
        return ShearCoupling(
            mean=d,
            scale=d,
            input_names=tuple(meta["input_names"]),
            obs_params=obs_p,
            obs_output_names=tuple(meta.get("obs_output_names", ())),
            resp_params=resp_p,
            resp_output_names=tuple(meta.get("resp_output_names", ())),
        )
    sizes = meta["sizes"]
    params = [(jnp.zeros((m, n)), jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]
    d = jnp.zeros(sizes[0])
    names = tuple(meta["input_names"])
    if name == "detection":
        slope = jnp.zeros(3) if meta.get("has_ellipticity_slope") else None
        return Detection(params=params, mean=d, scale=d, calibration=jnp.zeros(2), input_names=names,
                         ellipticity_slope=slope)
    if name == "measurement":
        k = jnp.zeros(len(meta["output_names"]))
        return Measurement(params=params, mean=d, scale=d, out_mean=k, out_scale=k, out_min=k, out_max=k,
                           n_components=meta["n_components"], input_names=names,
                           output_names=tuple(meta["output_names"]))
    if name == "shapes":
        return Shapes(params=params, mean=d, scale=d, additive=jnp.zeros(2), input_names=names)
    return ShearResponse(params=params, mean=d, scale=d, selection=jnp.zeros(()), input_names=names)
