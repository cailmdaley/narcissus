"""Emulated catalogue-level observation: ``observe(c, cond, latents) -> c_hat``.

Catalogue schema
----------------
- ``c``: length-``n`` arrays ``mag``, ``hlr`` (arcsec), optional ``kappa``,
  ``ra``, ``dec``, ``e_int`` ``(n, 2)`` (required with a shapes layer),
  ``e`` ``(n, 2)`` (optional pre-lensed/aligned ellipticity; un-lensed by
  ``-g`` so intrinsic alignments in ``e`` enter the shapes layer),
  ``gamma`` ``(n, 2)`` (the shear; required with a shear-response or
  shear-coupling layer, which act on ``gamma / (1 - kappa)``), and any extra
  input columns used by the model (e.g. ``blend_flux``, ``blend_dmag``,
  ``blend_dist``).
- ``cond``: ``transfer`` (`TransferModel`), optional ``selection`` mapping
  column names to ``(lo, hi)`` or ``(lo, hi, width)``, optional ``m``
  (scalar, per-bin, or per-galaxy multiplicative shear calibration),
  ``e_psf`` ``(2,)`` or ``(n, 2)`` (required with a shapes layer), optional
  ``features(c_lensed, cond) -> inputs``, and any condition columns used by
  the model.
- ``c_hat``: aligned arrays ``ra``, ``dec`` (when in ``c``), ``p_det``,
  ``weight``, ``model.measurement.output_names``, and ``e`` ``(n, 2)`` (when
  ``model.shapes`` is set).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from ..galaxies.catalog import per_galaxy
from . import transfer

__all__ = ["draw_latents", "observe", "observe_sampled"]


def draw_latents(
    key: Array, cond: Mapping[str, Any], n: int, *, dtype: Any = jnp.float32
) -> dict[str, Array]:
    """Draw the explicit latent dict for `observe` and `observe_sampled`."""
    return transfer.draw_latents(key, cond["transfer"], n, dtype=dtype)


# @sc [label:invariant] emulated-magnify-once
# Applies exact nonlinear magnification mu = 1 / ((1 - kappa)^2 - |gamma|^2) once to pre-lensing mag and hlr.
def _magnify(c: Mapping[str, ArrayLike]) -> dict[str, Array]:
    out = {k: jnp.asarray(v) for k, v in c.items()}
    if "kappa" not in out and "gamma" not in out:
        return out
    kappa = out["kappa"] if "kappa" in out else 0.0
    g2 = jnp.sum(out["gamma"] ** 2, axis=-1) if "gamma" in out else 0.0
    mu = 1.0 / ((1.0 - kappa) ** 2 - g2)
    if "mag" in out:
        out["mag"] = out["mag"] - 2.5 * jnp.log10(mu)
    if "hlr" in out:
        out["hlr"] = out["hlr"] * jnp.sqrt(mu)
    return out


def _build_inputs(
    model: transfer.TransferModel, c_lensed: Mapping[str, Array], cond: Mapping[str, Any], n: int
) -> dict[str, Array]:
    if "features" in cond:
        return {k: jnp.asarray(v) for k, v in cond["features"](c_lensed, cond).items()}
    names = dict.fromkeys(
        name
        for layer in (model.detection, model.measurement, model.shapes, model.response, model.coupling)
        if layer is not None
        for name in layer.input_names
        if name not in transfer._measured_inputs(layer, model.measurement)
    )
    derived: dict[str, Array] = {}
    if ("e_sq" in names and "e_sq" not in c_lensed and "e_sq" not in cond) or (
        "e_dot_psf" in names and "e_dot_psf" not in c_lensed and "e_dot_psf" not in cond
    ):
        if model.coupling is not None:  # that layer holds the whole effect of shear
            e_l = c_lensed["e_int"]
        elif "e" in c_lensed:
            e_l = c_lensed["e"]
        else:
            e_int = c_lensed["e_int"]
            gamma = c_lensed["gamma"] if "gamma" in c_lensed else jnp.zeros_like(e_int)
            e_l = transfer.lensed_ellipticity(e_int, gamma, c_lensed.get("kappa"))
        derived["e_sq"] = jnp.sum(e_l ** 2, axis=-1)
        if "e_dot_psf" in names:
            e_psf = jnp.broadcast_to(jnp.asarray(cond["e_psf"], dtype=e_l.dtype), (n, 2))
            derived["e_dot_psf"] = jnp.sum(e_l * e_psf, axis=-1)
    return {
        name: (
            c_lensed[name]
            if name in c_lensed
            else (derived[name] if name in derived else jnp.broadcast_to(jnp.asarray(cond[name]), (n,)))
        )
        for name in names
    }


def _selection_weight(
    model: transfer.TransferModel,
    inputs: Mapping[str, Array],
    raw: Mapping[str, Array],
    cond: Mapping[str, Any],
    n: int,
    *,
    sampled: bool,
) -> Array:
    p_det, weight = raw["p_det"], raw["weight"]
    sel: Mapping[str, tuple[Any, ...]] = cond.get("selection") or {}
    if not sel:
        return weight
    if sampled:
        keep = jnp.ones(n, dtype=bool)
        for col, spec in sel.items():
            val = raw[col] if col in raw else inputs[col]
            if spec[0] is not None:
                keep = keep & (val >= jnp.asarray(spec[0], dtype=val.dtype))
            if spec[1] is not None:
                keep = keep & (val <= jnp.asarray(spec[1], dtype=val.dtype))
        return weight * keep.astype(p_det.dtype)
    # The exact cut probability averages over the measured quantity, so it holds only when the drawn
    # ellipticity does not depend on it; otherwise the cut acts on the drawn value.
    shapes_see_y = model.coupling is not None or any(
        transfer._measured_inputs(layer, model.measurement) for layer in (model.shapes, model.response)
    )
    if (
        len(sel) == 1
        and not shapes_see_y
        and model.measurement is not None
        and next(iter(sel)) in model.measurement.output_names
    ):
        col = next(iter(sel))
        lo, hi = sel[col][0], sel[col][1]
        zeros = {name: jnp.zeros(n, dtype=p_det.dtype) for name in model.measurement.output_names}
        cdf = lambda v: transfer.measurement_marginal_cdf(
            model.measurement, inputs, {**zeros, col: jnp.broadcast_to(jnp.asarray(v, dtype=p_det.dtype), (n,))}
        )[col]
        lo_cdf = cdf(lo) if lo is not None else 0.0
        hi_cdf = cdf(hi) if hi is not None else 1.0
        return weight * (hi_cdf - lo_cdf)
    p_cut = jnp.ones(n, dtype=p_det.dtype)
    for col, spec in sel.items():
        val = raw[col] if col in raw else inputs[col]
        w = jnp.asarray(spec[2] if len(spec) > 2 else 0.05, dtype=val.dtype)
        if spec[0] is not None:
            p_cut = p_cut * jax.nn.sigmoid((val - jnp.asarray(spec[0], dtype=val.dtype)) / w)
        if spec[1] is not None:
            p_cut = p_cut * jax.nn.sigmoid((jnp.asarray(spec[1], dtype=val.dtype) - val) / w)
    return weight * p_cut


def _run(
    c: Mapping[str, ArrayLike], cond: Mapping[str, Any], latents: Mapping[str, ArrayLike] | None, *, sampled: bool
) -> dict[str, Array]:
    model: transfer.TransferModel = cond["transfer"]
    c_lensed = _magnify(c)
    n = next(iter(c_lensed.values())).shape[0]
    inputs = _build_inputs(model, c_lensed, cond, n)
    dtype = next(iter(inputs.values())).dtype
    e_psf = jnp.broadcast_to(jnp.asarray(cond["e_psf"], dtype=dtype), (n, 2)) if model.shapes is not None else None
    needs_gamma = model.shapes is not None and (model.response is not None or model.coupling is not None)
    g_true = (
        transfer.reduced_shear(c_lensed["gamma"], c_lensed.get("kappa")).astype(dtype)
        if needs_gamma or (model.shapes is not None and "e" in c_lensed and "gamma" in c_lensed)
        else None
    )
    if model.shapes is not None:
        e_rand = jnp.asarray(c_lensed["e_int"], dtype=dtype)
        if "e" in c_lensed:
            e_obs_true = jnp.asarray(c_lensed["e"], dtype=dtype)
            e_aligned = transfer.lensed_ellipticity(e_obs_true, -g_true) if g_true is not None else e_obs_true
        else:
            e_aligned = e_rand
        if cond.get("m") is not None:
            tomo_bin = c_lensed.get("tomo_bin", cond.get("tomo_bin"))
            m = (
                per_galaxy(cond["m"], tomo_bin, n, dtype)
                if tomo_bin is not None
                else jnp.broadcast_to(jnp.asarray(cond["m"], dtype=dtype), (n,))
            )
            scale = (1.0 + m)[:, None]
            e_int = e_rand + scale * (e_aligned - e_rand)
            g = g_true * scale if needs_gamma else None
        else:
            e_int = e_aligned
            g = g_true if needs_gamma else None
    else:
        e_int = None
        g = None

    raw = transfer.apply(
        model, inputs, latents, selection="sample" if sampled else "expected",
        e_int=e_int, e_psf=e_psf, gamma=g,
    )
    c_hat: dict[str, Array] = {k: c_lensed[k] for k in ("ra", "dec") if k in c_lensed}
    c_hat["p_det"] = raw["p_det"]
    weight = _selection_weight(model, inputs, raw, cond, n, sampled=sampled)
    if "weight" in c_lensed:
        weight = weight * jnp.asarray(c_lensed["weight"], dtype=weight.dtype)
    c_hat["weight"] = weight
    if model.measurement is not None:
        c_hat.update({name: raw[name] for name in model.measurement.output_names})
    if model.shapes is not None:
        c_hat["e"] = raw["e"]
    return c_hat


# @sc [decision:observe_and_transfer.observation_layer,label:contract] observe-uniform-aligned-signature
# Analytic and emulated backends share observe(c, cond, latents) -> c_hat while pixels takes (c, cond, seed=0); all return length-n arrays aligned 1-to-1 to c with static shapes via weight.
def observe(
    c: Mapping[str, ArrayLike], cond: Mapping[str, Any], latents: Mapping[str, ArrayLike] | None = None
) -> dict[str, Array]:
    """Observe ``c`` through ``cond["transfer"]`` with smooth selection weights."""
    return _run(c, cond, latents, sampled=False)


def observe_sampled(
    c: Mapping[str, ArrayLike], cond: Mapping[str, Any], latents: Mapping[str, ArrayLike]
) -> dict[str, Array]:
    """Observe ``c`` with hard Bernoulli detection and hard cuts from ``latents``."""
    return _run(c, cond, latents, sampled=True)
