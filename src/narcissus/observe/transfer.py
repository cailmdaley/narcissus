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
  layer ``e_obs = A e_int + R gamma + alpha e_psf + c + n(sigma)`` whose spin-0
  coefficients are functions of the inputs, with the shear response ``R``
  fitted from paired sheared measurement arms. Their inputs can include measured
  quantities, so the model is ``P(detected | x) p(y | x) p(e | x, y)`` and a
  weight or cut on the measured ``y`` also selects on shape, as it does in data.
- `fit_shear_coupling`: how far each measured quantity moves when a galaxy is
  sheared along its own measured ellipticity, ``kappa_k(x, y) (e . gamma)``.

A shape, shear-response or shear-coupling input is read as measured when its name is an output
of the measurement layer and not one of that layer's inputs; a name that is both
means the true property.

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
    """Spin-2 shape transfer ``e_obs = A e_int + alpha e_psf + c + n(sigma)``.

    The isotropic noise ``n(sigma)`` stays inside the unit disc: ``|n|^2 = 1 - exp(-sigma^2 |z|^2)``
    for a unit-normal pair ``z``, which is ``sigma z`` when ``sigma`` is small and has variance
    ``sigma^2 / (1 + 2 sigma^2)`` per component for any ``sigma``.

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
    """Shift of measured quantities under shear, ``kappa_k(inputs) (e . gamma)``.

    ``e`` is the object's own measured ellipticity: shear along it makes the
    object look, for example, larger, and shear across it does nothing at first order.
    This is the whole effect of shear on the measured quantities and on the cuts applied to
    them. In a model with this layer the detection and measurement layers see the unsheared
    true properties, and an output not listed in ``output_names`` does not move.

    A catalogue often stores a quantity ``q`` that it requires to exceed a limit as
    ``y = log10(q - limit)``, which runs to minus infinity at the limit. For such an output
    ``kappa`` is the shift of ``ln q``, which stays finite at the limit. For any other output
    ``kappa`` is the shift of ``y`` itself.

    Attributes
    ----------
    params
        Network weights mapping standardised inputs to ``kappa``, one value per output.
    mean, scale
        Input standardisation, shape ``(D,)``.
    input_names, output_names
        Names of the ``D`` input columns and of the measured outputs that shift.
    limits
        For each output, the ``limit`` in ``y = log10(q - limit)``, or None.
    lowest
        For each output, the smallest ``y`` fitted on; ``kappa`` keeps its value there below it.
    """

    params: Params
    mean: jax.Array
    scale: jax.Array
    lowest: jax.Array
    input_names: tuple[str, ...] = field(metadata=dict(static=True))
    output_names: tuple[str, ...] = field(metadata=dict(static=True))
    limits: tuple[float | None, ...] = field(metadata=dict(static=True))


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
    logit = model.calibration[0] * _evaluate(model, inputs)[:, 0] + model.calibration[1]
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
    ``log(s/n - threshold)`` for a quantity cut at a threshold). When one output
    follows the others along a tight curved relation, give its excess over that
    relation instead: Gaussian components are flat, so they blur a thin curved
    sheet, and with it anything that depends on the position across the sheet.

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
        chol = _lower_factor(inv_raw)
        min_diag = 1e-6 * scale_s
        eye_d = jnp.eye(d, dtype=chol.dtype)
        chol = jnp.where(eye_d.astype(bool), jnp.maximum(chol, min_diag), chol)
    return jax.nn.softmax(logits, axis=-1), mu_raw, chol


def _lower_factor(a: Array) -> Array:
    """Lower-triangular ``L`` with ``L L^T = a^T a``, by QR so that the condition number is not squared."""
    chol = jnp.swapaxes(jnp.linalg.qr(a, mode="r"), -1, -2)
    diag = jnp.diagonal(chol, axis1=-2, axis2=-1)
    return chol * jnp.where(diag < 0.0, -1.0, 1.0)[..., None, :]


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
    """Expectation of ``fn`` inside ``bounds`` from precomputed Gaussian-mixture moments.

    Integrates each component one quantity at a time, conditional on those before it:
    Gauss-Hermite nodes where a quantity has no bounds, and otherwise Gauss-Legendre nodes
    in ``t`` with the probability between the bounds set to ``t^2 (3 - 2t)``. That map crowds
    nodes toward both ends, where the integrand has a logarithmic singularity in probability;
    evenly spread nodes miss the tails that a steep weight picks out.
    """
    n, n_comp = weights.shape
    dtype = weights.dtype
    gh_x, gh_w = (jnp.asarray(a, dtype=dtype) for a in np.polynomial.hermite_e.hermegauss(n_quad))
    gh_w = gh_w / math.sqrt(2.0 * math.pi)
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    t = 0.5 * (gl_x + 1.0)
    u, u_w = (jnp.asarray(a, dtype=dtype) for a in (t * t * (3.0 - 2.0 * t), 3.0 * t * (1.0 - t) * gl_w))

    comp_w = weights[:, :, None]
    z: list[Array] = []
    y: list[Array] = []
    for i, name in enumerate(out_names):
        lo, hi = (None, None) if bounds is None else bounds.get(name, (None, None))
        sd = chol[..., i, i:i + 1]
        mean = mu[..., i:i + 1] + sum(chol[..., i, k:k + 1] * z[k] for k in range(i))
        if lo is None and hi is None:
            z_new = jnp.broadcast_to(gh_x, (*mean.shape, n_quad))
            comp_w = comp_w[..., None] * gh_w
        else:
            p_lo = _bound_prob(lo, mean, sd, is_upper=False, n=n, dtype=dtype)
            p_hi = _bound_prob(hi, mean, sd, is_upper=True, n=n, dtype=dtype)
            inside = jnp.maximum(p_hi - p_lo, 0.0)[..., None]
            z_new = _norm_ppf(p_lo[..., None] + inside * u)
            comp_w = comp_w[..., None] * inside * u_w
        y_new = mean[..., None] + sd[..., None] * z_new
        z, y = ([jnp.repeat(a, n_quad, axis=-1) for a in old] + [new.reshape(n, n_comp, -1)]
                for old, new in ((z, z_new), (y, y_new)))
        comp_w = comp_w.reshape(n, n_comp, -1)

    return jax.tree_util.tree_map(
        lambda v: jnp.sum(comp_w.reshape(comp_w.shape + (1,) * (v.ndim - 3)) * v, axis=(1, 2)),
        fn(dict(zip(out_names, y))),
    )


def _flux_from_gaussian(
    weights: Array,
    mu: Array,
    chol: Array,
    fn: Callable[[dict[str, Array]], Array],
    out_names: tuple[str, ...],
    name: str,
    at: ArrayLike,
    bounds: Mapping[str, tuple[ArrayLike | None, ArrayLike | None]],
    *,
    n_quad: int,
) -> Array:
    """Integral of ``p(y) fn(y)`` over the face ``y[name] = at`` of the box ``bounds``, per object."""
    k = out_names.index(name)
    others = [i for i in range(len(out_names)) if i != k]
    factor = _lower_factor(jnp.swapaxes(chol[..., [k, *others], :], -1, -2))  # the same Gaussian with ``name`` first
    sd = factor[..., 0, 0]
    at = jnp.broadcast_to(jnp.asarray(at, dtype=weights.dtype), weights.shape[:1])[:, None]
    z = (at - mu[..., k]) / sd
    on_face = weights * jnp.exp(-0.5 * z**2) / (math.sqrt(2.0 * math.pi) * sd)
    if not others:
        return jnp.sum(on_face * fn({name: jnp.broadcast_to(at, z.shape)[..., None]})[..., 0], axis=1)
    return _expectation_from_gaussian(
        on_face, mu[..., jnp.asarray(others)] + factor[..., 1:, 0] * z[..., None], factor[..., 1:, 1:],
        lambda y: fn({**y, name: at[..., None]}), tuple(out_names[i] for i in others), bounds=bounds, n_quad=n_quad)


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

    Supports 1, 2, or 3 outputs in ``outputs``, with ``n_quad`` nodes per output on
    each Gaussian component: Gauss-Hermite for an output without bounds, and
    Gauss-Legendre between the bounds otherwise. ``fn`` receives a dict mapping each name in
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
    """Fit the spin-2 shape transfer ``e_obs = A e_int + alpha e_psf + c + n(sigma)``.

    ``A``, ``alpha`` and ``sigma`` are spin-0 functions of the inputs (a small
    network), ``c`` is a constant spin-2 offset and ``n(sigma)`` isotropic noise
    (see `Shapes`), so the layer is rotation-equivariant by construction: rotating
    ``e_int`` and ``e_psf`` by an angle rotates the predicted ``e_obs`` by the
    same angle. Fitted on detected objects by maximising a Gaussian likelihood with
    the noise's variance, which recovers the mean and variance of ``e_obs``
    whatever the shape of its distribution.

    Parameters
    ----------
    inputs
        Mapping from input name to a length-``N`` array. Include every measured
        quantity a later weight or cut will use: at fixed true properties the
        measured shape still depends on them, and a sample weighted by a quantity
        missing here gets the wrong shape noise.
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
    whiten = _whitening(xs)
    theta = (_init_mlp(k_init, (x.shape[1], *hidden, 3)), jnp.zeros(2))
    # A few objects far from the rest can throw an unclipped fit into a much worse minimum, depending on the key.
    params, c = _adam(_shape_loss, theta, (xs @ whiten, e_int, e_psf, e_obs, w), key=k_fit, steps=steps,
                      batch_size=batch_size, learning_rate=learning_rate, max_gradient=1.0)
    return Shapes(params=_unwhiten(params, whiten), mean=mean, scale=scale, additive=c, input_names=names)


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
        Mapping from input name to a length-``N`` array; measured quantities
        from the unsheared arm can be among them.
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
    whiten = _whitening(xs)
    params = _init_mlp(k_init, (x.shape[1], *hidden, 1))
    w_last, b_last = params[-1]
    r_mean = jnp.sum(w * r) / jnp.sum(w)
    params = [*params[:-1], (w_last, b_last + r_mean)]
    loss = partial(_response_loss, weight_decay=float(weight_decay))
    params = _adam(loss, params, (xs @ whiten, r, w), key=k_fit, steps=steps,
                   batch_size=batch_size, learning_rate=learning_rate)
    return ShearResponse(params=_unwhiten(params, whiten), mean=mean, scale=scale,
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
    measurement: Measurement | None = None,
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

    ``measurement`` is needed when ``shapes`` or ``response`` takes measured
    quantities, which are then drawn from it.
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

    l0 = (detection.calibration[0] * _evaluate(detection, inputs)[:, 0] + detection.calibration[1]).astype(jnp.float64)

    n, half_mc = l0.shape[0], max(int(n_mc) // 2, 1)
    cols = {k: jnp.asarray(v)[:, None] for k, v in inputs.items()}
    measured = {*_measured_inputs(shapes, measurement), *_measured_inputs(response, measurement)}
    if measured:
        k_u, k_z = jax.random.split(jax.random.fold_in(key, 1))
        y = jax.vmap(partial(sample_measurement, measurement, inputs), out_axes=1)(
            jax.random.uniform(k_u, (half_mc, n)),
            jax.random.normal(k_z, (half_mc, n, len(measurement.output_names))),
        )
        cols.update({name: y[name] for name in measured})
    coef = _evaluate(shapes, cols).astype(jnp.float64)
    mu0 = (
        coef[..., 0:1] * jnp.asarray(e_int, dtype=jnp.float64)[:, None]
        + coef[..., 1:2] * jnp.asarray(e_psf, dtype=jnp.float64)[:, None]
        + shapes.additive.astype(jnp.float64)
    )
    noise = _disc_noise(coef[..., 2:3], jax.random.normal(key, (n, half_mc, 2), dtype=jnp.float64))
    e0_mc = jnp.concatenate([mu0 + noise, mu0 - noise], axis=1)
    e_sq_0 = jnp.sum(e0_mc ** 2, axis=-1)
    e_sq_ref = float(jnp.mean(e_sq_0))

    r_half = jnp.broadcast_to(_evaluate(response, cols)[..., 0].astype(jnp.float64), (n, half_mc))
    dr = float(step) * jnp.concatenate([r_half, r_half], axis=1)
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


def _mean_shape_slope(
    measurement: Measurement | None, shapes: Shapes, inputs: Mapping[str, Float[ArrayLike, " n"]]
) -> Float[Array, " n"]:
    """Intrinsic-shape coefficient ``A`` averaged over the measured quantities, ``E[A | x]``."""
    measured = _measured_inputs(shapes, measurement)
    if not measured:
        return _evaluate(shapes, inputs)[:, 0]
    cols = {k: jnp.asarray(v)[:, None, None] for k, v in inputs.items()}
    return measurement_expectation(
        measurement, inputs, lambda y: _evaluate(shapes, {**cols, **_measured_columns(shapes, measurement, y)})[..., 0], outputs=measured
    )


def fit_shear_coupling(
    inputs: Mapping[str, jax.Array],
    *,
    e_plus: jax.Array,
    e_minus: jax.Array,
    y_plus: Mapping[str, jax.Array],
    y_minus: Mapping[str, jax.Array],
    step: float,
    key: jax.Array,
    weight: jax.Array | None = None,
    hidden: Sequence[int] = (32, 32),
    steps: int = 20_000,
    batch_size: int = 8192,
    learning_rate: float = 2e-3,
    weight_decay: float = 3e-5,
    limits: Mapping[str, float] | None = None,
) -> ShearCoupling:
    """Fit how far measured quantities move when an object is sheared along its measured ellipticity.

    With ``xi_k = 0.5 (dy_k / dgamma) . e`` from the sheared arms and
    ``v = 0.5 |e|^2``, the fitted ``kappa_k`` satisfies
    ``E[xi_k | inputs] = kappa_k(inputs) E[v | inputs]``, with ``ln q_k`` in place of
    ``y_k`` for the outputs in ``limits``.

    Parameters
    ----------
    inputs
        Mapping from input name to length-``N`` array on detected training rows. Include
        the measured quantities that shape depends on: how far a quantity moves per
        ``e . gamma`` can depend on them, and so then does the selection response of a
        weight or cut.
    e_plus, e_minus
        Sheared-arm ellipticities, shape ``(N, 2)`` (columns for components 1 and 2);
        entries may be ``NaN`` when one component pair is absent.
    y_plus, y_minus
        Mappings from measured output name to sheared-arm values of shape
        ``(N, 2)`` in the units of the measurement layer's outputs (for example
        ``"log_s2n"`` and ``"log_T_ratio"``).
    step
        Applied shear per arm.
    key
        JAX PRNG key.
    weight
        Optional length-``N`` sample weights (for example ``1 / N_inj``).
    hidden, steps, batch_size, learning_rate
        MLP architecture and Adam settings.
    weight_decay
        L2 regularisation on MLP weight matrices.
    limits
        ``{name: limit}`` for the outputs stored as ``log10(q - limit)`` because the
        catalogue requires ``q > limit``. Give zero weight to rows within a few shifts of a
        limit: there both sheared arms exist only when the shift is small, so the pairs
        understate it. The layer keeps the shift of the lowest row that has weight.
    """
    names, out_names = tuple(inputs), tuple(y_plus)
    ep, em = np.asarray(e_plus, dtype=np.float64), np.asarray(e_minus, dtype=np.float64)
    limit = tuple((limits or {}).get(k) for k in out_names)
    yp, ym = (np.stack([np.asarray(_shift_coordinate(jnp.asarray(y[k], dtype=jnp.float64), lim))
                        for k, lim in zip(out_names, limit)], axis=-1) for y in (y_plus, y_minus))
    dy = (yp - ym) / (2.0 * step)
    e_mid = 0.5 * (ep + em)
    ok = np.isfinite(e_mid) & np.isfinite(dy).all(axis=-1)
    rows = np.flatnonzero(ok.any(axis=1))
    ok, dy, e_mid = ok[rows], dy[rows], np.where(ok[rows], e_mid[rows], 0.0)
    count = ok.sum(axis=1)
    xi = np.sum(np.where(ok[..., None], dy, 0.0) * e_mid[..., None], axis=1) / count[:, None]
    root_v = np.sqrt(np.sum(e_mid**2, axis=1) / count + 1e-12)

    cols = {k: jnp.asarray(inputs[k], dtype=jnp.float32)[rows] for k in names}
    x = _stack(cols, names)
    mean, scale = _moments(x)
    w = (np.ones(len(rows)) if weight is None else np.asarray(weight, dtype=np.float64)[rows]) * 0.5 * count
    target = xi / root_v[:, None]
    spread = np.sqrt(np.sum(w[:, None] * target**2, axis=0) / np.sum(w))  # so that every output counts equally
    xs = (x - mean) / scale
    whiten = _whitening(xs)
    k_init, k_fit = jax.random.split(key)
    params = _init_mlp(k_init, (x.shape[1], *hidden, len(out_names)))
    start = np.sum(w[:, None] * xi, axis=0) / np.sum(w * root_v**2)
    params = [*params[:-1], (params[-1][0] * 0.1, jnp.asarray(start / spread, jnp.float32))]
    params = _adam(
        partial(_coupling_loss, weight_decay=float(weight_decay)), params,
        (xs @ whiten, (target / spread).astype(np.float32), root_v.astype(np.float32), w.astype(np.float32)),
        key=k_fit, steps=steps, batch_size=batch_size, learning_rate=learning_rate,
    )
    last = tuple(p * jnp.asarray(spread, jnp.float32) for p in params[-1])
    lowest = jnp.asarray([jnp.min(cols[k][w > 0]) if k in cols else -jnp.inf for k in out_names], jnp.float32)
    return ShearCoupling(params=_unwhiten([*params[:-1], last], whiten), mean=mean, scale=scale, lowest=lowest,
                         input_names=names, output_names=out_names, limits=limit)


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
    """Map explicit unit-normal latents to measured ellipticities ``e_obs = A e_int + R gamma + alpha e_psf + c + n(sigma)``.

    The noise has the right variance at each input but not the full distribution of
    ``|e|``, which is narrower than drawn when a measured quantity nearly determines it.

    Parameters
    ----------
    shapes
        Fitted `Shapes`.
    inputs
        Mapping from input name to a length-``N`` array, including the measured
        quantities the layers take as inputs.
    e_int, e_psf
        Intrinsic and PSF ellipticities, shape ``(N, 2)``.
    z_shapes
        Unit-normal latents ``z`` of the noise, shape ``(N, 2)``.
    response, gamma
        Fitted `ShearResponse` and the true reduced shear at each object, shape
        ``(N, 2)``; both or neither.

    Returns
    -------
    jax.Array
        Measured ellipticities, shape ``(N, 2)``, in the convention of the inputs.
        Differentiable with respect to inputs, ellipticities, shear and ``z_shapes``.
    """
    a, alpha, log_sigma = jnp.moveaxis(_evaluate(shapes, inputs), -1, 0)
    e = a[:, None] * jnp.asarray(e_int) + alpha[:, None] * jnp.asarray(e_psf) + shapes.additive
    e = e + _disc_noise(log_sigma[:, None], jnp.asarray(z_shapes, dtype=e.dtype))
    if response is not None:
        e = e + _evaluate(response, inputs)[:, :1] * jnp.asarray(gamma)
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

    Each object's measured quantities are drawn first, then its ellipticity given
    them, then its detection; with a shear-coupling layer the measured quantities
    then shift by ``kappa (e . gamma)``, so cuts on a sheared catalogue carry
    their selection response. An object that shear takes below the limit of a quantity
    stored as ``log10(q - limit)`` gets ``weight = 0``; objects that shear would bring
    above it are not drawn, so cut further from the limit than the shift.

    Objects are processed ``chunk_size`` at a time under `jax.lax.map`, so
    peak memory is set by the chunk, not by ``N``, and draws are independent
    of ``chunk_size``.

    Parameters
    ----------
    model
        Fitted `TransferModel`.
    inputs
        Mapping from input name to a length-``N`` array; must contain every
        column the fitted layers use, except measured quantities.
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
    extra: dict[str, Any] = {}
    if selection == "sample":
        extra["u_det"] = lat["u_det"]
    if model.measurement is not None:
        extra.update(u_meas=lat["u_meas"], z_meas=lat["z_meas"])
    if model.shapes is not None:
        extra.update(e_int=e_int, e_psf=e_psf, z_shape=lat["z_shape"])
        if model.response is not None:
            extra["gamma"] = gamma
    columns = jax.tree_util.tree_map(jnp.asarray, (dict(inputs), extra))

    n = next(iter(columns[0].values())).shape[0]
    size = min(chunk_size, n)
    n_chunks = -(-n // size)
    pad = n_chunks * size - n

    def chunked(a):
        a = jnp.concatenate([a, jnp.repeat(a[-1:], pad, axis=0)]) if pad else a
        return a.reshape(n_chunks, size, *a.shape[1:])

    def one_chunk(columns):
        cols, ext = columns
        out: dict[str, Array] = {}
        if model.measurement is not None:
            out.update(sample_measurement(model.measurement, cols, ext["u_meas"], ext["z_meas"]))
        if model.shapes is not None:
            measured = {
                name: out[name]
                for layer in (model.shapes, model.response, model.coupling)
                for name in _measured_inputs(layer, model.measurement)
            }
            out["e"] = sample_shapes(model.shapes, {**cols, **measured}, ext["e_int"], ext["e_psf"], ext["z_shape"],
                                     response=model.response, gamma=ext.get("gamma"))
        p_det = detection_probability(model.detection, cols, e=out.get("e"))
        out["p_det"] = p_det
        out["weight"] = (ext["u_det"] < p_det).astype(p_det.dtype) if selection == "sample" else p_det
        if model.coupling is not None:
            layer = model.coupling
            shift = _shift_per_shear(layer, {**cols, **measured}) * jnp.sum(out["e"] * ext["gamma"], axis=-1, keepdims=True)
            for k, (name, limit) in enumerate(zip(layer.output_names, layer.limits)):
                if limit is None:
                    out[name] = out[name] + shift[:, k]
                else:
                    above = (limit + 10.0 ** out[name]) * jnp.exp(shift[:, k]) - limit
                    out["weight"] = jnp.where(above > 0, out["weight"], 0.0)
                    out[name] = jnp.log10(jnp.maximum(above, 1e-6))
        return out

    if n_chunks == 1:
        return one_chunk(columns)
    out = jax.lax.map(one_chunk, jax.tree_util.tree_map(chunked, columns))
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
    x = jnp.stack(jnp.broadcast_arrays(*(jnp.asarray(columns[n]) for n in names)), axis=-1)
    return x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)


def _evaluate(layer, columns: Mapping[str, jax.Array]) -> jax.Array:
    """Network output ``(..., H)`` of a fitted layer at named columns that broadcast to ``(...)``."""
    return _mlp(layer.params, (_stack(columns, layer.input_names) - layer.mean) / layer.scale)


def _shift_coordinate(y: jax.Array, limit: float | None) -> jax.Array:
    """The quantity whose shift a shear-coupling layer gives: ``ln q`` for ``y = log10(q - limit)``, else ``y``."""
    return y if limit is None else jnp.log(limit + 10.0**y)


def _shift_slope(y: jax.Array, limit: float | None) -> jax.Array:
    """``dy / d(_shift_coordinate)``."""
    return jnp.ones_like(y) if limit is None else (1.0 + limit * 10.0 ** (-y)) / math.log(10.0)


def _shift_per_shear(layer: ShearCoupling, columns: Mapping[str, jax.Array]) -> jax.Array:
    """``kappa (..., K)`` at named columns: the shift of each output's `_shift_coordinate` per ``e . gamma``."""
    fitted = {n: jnp.maximum(columns[n], layer.lowest[k]) for k, n in enumerate(layer.output_names) if n in columns}
    return _evaluate(layer, {**columns, **fitted})


def _noise_variance(log_sigma: jax.Array) -> jax.Array:
    """Variance per component of `_disc_noise`: ``sigma^2 / (1 + 2 sigma^2)``, below the disc's limit of 1/2."""
    return 0.5 * jax.nn.sigmoid(2.0 * log_sigma + math.log(2.0))


def _disc_noise(log_sigma: jax.Array, z: jax.Array) -> jax.Array:
    """Isotropic noise inside the unit disc along ``z (..., 2)``, with ``|n|^2 = 1 - exp(-sigma^2 |z|^2)``."""
    sigma = jnp.exp(log_sigma)
    q = sigma**2 * jnp.sum(z**2, axis=-1, keepdims=True) + 1e-30
    return sigma * z * jnp.sqrt(-jnp.expm1(-q) / q)


def _measured_inputs(layer, measurement: Measurement | None) -> tuple[str, ...]:
    """Inputs of ``layer`` that are measured quantities: outputs of ``measurement`` that are not also its inputs."""
    if layer is None or measurement is None:
        return ()
    return tuple(n for n in layer.input_names if n in measurement.output_names and n not in measurement.input_names)


def _measured_columns(layer, measurement: Measurement | None, y: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    """The measured inputs of ``layer`` taken from ``y``, held inside the range the layers were fitted on."""
    return {n: _in_fitted_range(measurement, n, y[n]) for n in _measured_inputs(layer, measurement)}


def _in_fitted_range(measurement: Measurement, name: str, y: jax.Array) -> jax.Array:
    k = measurement.output_names.index(name)
    return jnp.clip(y, measurement.out_min[k], measurement.out_max[k])


def _moments(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    mean = jnp.mean(x, axis=0)
    return mean, jnp.maximum(jnp.std(x, axis=0), 1e-6)


def _whitening(xs: jax.Array) -> jax.Array:
    """Matrix ``M`` that makes the standardised inputs ``xs @ M`` uncorrelated with unit variance.

    Measured quantities are strongly correlated, and the shape information sits in the direction where
    they vary least: at fixed signal-to-noise and size, the shape error alone tracks ``|e|^2``. Adam
    needs that direction on the same footing as the others to learn it.
    """
    values, vectors = jnp.linalg.eigh(xs.T @ xs / xs.shape[0])
    return vectors / jnp.sqrt(jnp.maximum(values, 1e-6))


def _unwhiten(params: Params, whiten: jax.Array) -> Params:
    """The same network as a function of the inputs before whitening."""
    (w, b), *rest = params
    return [(whiten @ w, b), *rest]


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


def _detection_loss(params, xb, yb, wb):
    return jnp.sum(wb * _bce(_mlp(params, xb)[:, 0], yb)) / jnp.sum(wb)


def _measurement_loss(params, xb, yb, wb):
    n_out = yb.shape[1]
    n_components = params[-1][1].shape[0] // (1 + n_out + n_out * (n_out + 1) // 2)
    return -jnp.sum(wb * _mixture_log_prob(params, xb, yb, n_components)) / jnp.sum(wb)


def _shape_loss(theta, xb, ei, ep, eo, wb):
    params, c = theta
    a, alpha, log_sigma = _mlp(params, xb).T
    r = eo - a[:, None] * ei - alpha[:, None] * ep - c
    variance = _noise_variance(log_sigma) + 1e-6  # keeps the likelihood finite while the network is still untrained
    nll = 0.5 * jnp.sum(r**2, axis=1) / variance + jnp.log(variance)
    return jnp.sum(wb * nll) / jnp.sum(wb)


def _coupling_loss(params, xb, tb, sb, wb, *, weight_decay: float = 0.0):
    err = jnp.mean(0.5 * (_mlp(params, xb) * sb[:, None] - tb) ** 2, axis=-1)
    return jnp.sum(wb * err) / jnp.sum(wb) + weight_decay * sum(jnp.sum(w * w) for w, _ in params)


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


def _adam(loss, params, data, *, key, steps, batch_size, learning_rate, max_gradient=math.inf, chunk=500):
    """Minibatch Adam with a cosine-decayed learning rate; returns the final parameters.

    Each minibatch gradient is scaled down to norm ``max_gradient`` when it is larger.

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
                loss=loss, steps=steps, batch_size=batch_size, learning_rate=learning_rate, max_gradient=max_gradient,
                w_dtype=w_dtype,
            )
        return state[0]

    data = tuple(jnp.asarray(d) for d in data)
    for start in range(0, steps, chunk):
        size = min(chunk, steps - start)
        keys = jax.random.split(jax.random.fold_in(key, start), size)
        state = _adam_chunk(state, data, keys, start, loss=loss, steps=steps, batch_size=batch_size,
                            learning_rate=learning_rate, max_gradient=max_gradient)
    return state[0]


def _clip_gradient(g, limit: float):
    norm = jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(g)))
    return jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, limit / (norm + 1e-30)), g)


@partial(jax.jit, static_argnames=("loss", "steps", "batch_size", "learning_rate", "max_gradient"))
def _adam_chunk(state, data, keys, t0, *, loss, steps, batch_size, learning_rate, max_gradient):
    n = data[0].shape[0]
    grad = jax.grad(loss)

    def body(state, inp):
        k, t = inp
        p, m, v = state
        idx = jax.random.randint(k, (batch_size,), 0, n)
        g = _clip_gradient(grad(p, *(d[idx] for d in data)), max_gradient)
        lr = learning_rate * 0.5 * (1 + jnp.cos(jnp.pi * t / steps))
        m = jax.tree_util.tree_map(lambda a, b: (0.9 * a + 0.1 * b).astype(a.dtype), m, g)
        v = jax.tree_util.tree_map(lambda a, b: (0.999 * a + 0.001 * b * b).astype(a.dtype), v, g)
        c1, c2 = 1 - 0.9 ** (t + 1), 1 - 0.999 ** (t + 1)
        p = jax.tree_util.tree_map(
            lambda a, b, c: (a - lr * (b / c1) / (jnp.sqrt(c / c2) + 1e-8)).astype(a.dtype), p, m, v
        )
        return (p, m, v), None

    return jax.lax.scan(body, state, (keys, t0 + jnp.arange(keys.shape[0])))[0]


@partial(jax.jit, static_argnames=("loss", "steps", "batch_size", "learning_rate", "max_gradient", "w_dtype"))
def _adam_chunk_alias(state, data_feat, prob, alias, keys, t0, *, loss, steps, batch_size, learning_rate, max_gradient, w_dtype):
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
        g = _clip_gradient(grad(p, *(d[idx] for d in data_feat), ones_w), max_gradient)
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
    meta = {"sizes": _mlp_sizes(layer.params),
            "input_names": list(layer.input_names)}
    if isinstance(layer, Detection) and layer.ellipticity_slope is not None:
        meta["has_ellipticity_slope"] = True
    if isinstance(layer, Measurement):
        meta["n_components"] = layer.n_components
    if isinstance(layer, Shapes):
        meta["noise"] = "unit disc"
    if isinstance(layer, (Measurement, ShearCoupling)):
        meta["output_names"] = list(layer.output_names)
    if isinstance(layer, ShearCoupling):
        meta["limits"] = list(layer.limits)
    return meta


def _layer_skeleton(name: str, meta: dict):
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
        if meta.get("noise") != "unit disc":
            raise ValueError("this file's shape layer gives sigma for unbounded Gaussian noise; refit it with fit_shapes")
        return Shapes(params=params, mean=d, scale=d, additive=jnp.zeros(2), input_names=names)
    if name == "coupling":
        out_names = tuple(meta["output_names"])
        return ShearCoupling(params=params, mean=d, scale=d, lowest=jnp.zeros(len(out_names)), input_names=names,
                             output_names=out_names, limits=tuple(meta["limits"]))
    return ShearResponse(params=params, mean=d, scale=d, selection=jnp.zeros(()), input_names=names)
