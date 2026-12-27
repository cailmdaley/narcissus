"""The shear field a source sample measures, with its higher-order terms.

A shear catalogue averages the shapes of the galaxies it contains, so the
measured field of a tomographic bin is not the plain projection
$\\gamma_b = \\sum_s p_{bs}\\, \\gamma_s$ of the Born shear of each shell. Four
effects change it, each switchable here:

- **Reduced shear**: galaxy shapes respond to $g = \\gamma / (1 - \\kappa)$.
- **Magnification bias**: lensing changes the number of sources above the
  flux and size cuts by $\\mu^{\\alpha - 1} \\approx 1 + 2(\\alpha - 1)\\kappa$,
  so regions of high convergence carry more weight.
- **Source clustering**: sources sit where matter is, so the bin average is
  weighted by $1 + b\\,\\delta$ at each shell, correlating the weight with the
  shear of the matter in front.
- **Multiplicative shear bias**: blending makes the measured shape respond to
  shear by a factor $1 + m$ that varies on the sky with the density of objects.

`source_shear_maps` forms the relative source number $N_b = \\sum_s n_{bs}$ and the
number-weighted mean shape per pixel $\\bar e_b = \\sum_s n_{bs} (1 + m_{bs}) e_s / N_b$, with
$n_{bs} = p_{bs} (1 + b_s\\delta_s)(1 + 2(\\alpha_b - 1)\\kappa_s)$ and
$e_s = g_s + \\gamma^I_s$, which is the expectation of a catalogue painted with
`catalog.paint_sources` from sources drawn by `clustering.sample_galaxies` with the
same bias and magnification slope. Which combination a two-point measurement
sees depends on its estimator: a shear map averaged per pixel correlates
$\\bar e_b$, while a pair-count estimator such as TreeCorr's correlates
$N_b\\,\\bar e_b$ and divides by the correlation of $N_b$, so magnification bias
and source clustering enter the two differently. It is pure map algebra on any grid
(HEALPix or Gauss-Legendre) and differentiable with respect to every input.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

__all__ = ["SourceShear", "source_shear_maps"]


class SourceShear(NamedTuple):
    """Output of `source_shear_maps`.

    Attributes
    ----------
    mean
        Number-weighted mean shape per pixel, `(B, 2, *map)`, HEALPix spin-2 convention.
    number
        Relative number of sources per pixel, `(B, *map)`; one everywhere when no
        effect changes the counts.
    """

    mean: jax.Array
    number: jax.Array


def source_shear_maps(
    kappa_shells: jax.Array,
    gamma_shells: jax.Array,
    weights: jax.Array,
    *,
    reduced_shear: bool = True,
    delta_shells: jax.Array | None = None,
    bias: float | jax.Array | None = None,
    mag_alpha: float | jax.Array | None = None,
    intrinsic_shells: jax.Array | None = None,
    shear_bias: float | jax.Array = 0.0,
) -> SourceShear:
    """Number-weighted mean shape and relative number of each source bin, with switchable higher-order terms.

    Parameters
    ----------
    kappa_shells
        Born convergence of sources on each shell plane, `(S, *map)`
        (`lensing.born_lensing(...).kappa_shells`).
    gamma_shells
        The matching shear, `(S, 2, *map)` (`lensing.kappa_to_shear` of each shell),
        HEALPix spin-2 convention.
    weights
        Fraction of each bin's sources in each shell, `(B, S)`
        (`theory.partition_nz(..., normalize=True).T`).
    reduced_shear
        Use $g = \\gamma/(1-\\kappa)$ (default) or $\\gamma$.
    delta_shells, bias
        Matter overdensity `(S, *map)` and linear source bias (scalar or `(S,)`);
        when both are given, sources cluster with weight $\\max(1 + b\\delta, 0)$.
    mag_alpha
        Number-count slope $\\alpha$ of each bin (scalar, `(B,)` or `(B, S)`); when
        given, sources are weighted by $\\max(1 + 2(\\alpha - 1)\\kappa, 0)$. $\\alpha = 1$
        is no magnification bias.
    intrinsic_shells
        Optional intrinsic-alignment shear of each shell, `(S, 2, *map)`
        (from `alignments.intrinsic_shear_alm` synthesised per shell), added to
        the lensing shear of the sources on that shell.
    shear_bias
        Multiplicative bias $m$ of the measured shape, broadcast against `(B, S, *map)`. For a
        bias that follows the local density of objects, pass $m_0 + m_1 x$ with $x$ the
        overdensity `(*map)` of the objects that blend. A zero-mean $x$ keeps the mean bias in
        $m_0$.

    Returns
    -------
    `SourceShear(mean, number)`: `(B, 2, *map)` mean shape and `(B, *map)` relative number.
    """
    kappa = jnp.asarray(kappa_shells)
    shape_s = jnp.asarray(gamma_shells)
    if reduced_shear:
        shape_s = shape_s / (1.0 - kappa)[:, None]
    if intrinsic_shells is not None:
        shape_s = shape_s + jnp.asarray(intrinsic_shells)
    n_shells = kappa.shape[0]
    extra = (1,) * (kappa.ndim - 1)
    w = jnp.asarray(weights, dtype=kappa.dtype)  # (B, S)
    w = w.reshape(w.shape + extra)  # (B, S, 1...)

    density = jnp.ones_like(kappa)
    if delta_shells is not None and bias is not None:
        b = jnp.broadcast_to(jnp.asarray(bias, dtype=kappa.dtype), (n_shells,)).reshape((n_shells,) + extra)
        density = jnp.maximum(1.0 + b * jnp.asarray(delta_shells), 0.0)
    number = w * density[None]  # (B, S, *map)
    if mag_alpha is not None:
        alpha = jnp.asarray(mag_alpha, dtype=kappa.dtype)
        alpha = jnp.broadcast_to(alpha.reshape(alpha.shape + (1,) * (2 - alpha.ndim)), w.shape[:2])
        alpha = alpha.reshape(alpha.shape + extra)
        number = number * jnp.maximum(1.0 + 2.0 * (alpha - 1.0) * kappa[None], 0.0)
    total = jnp.sum(number, axis=1)  # (B, *map)
    mean = jnp.einsum("bs...,sc...->bc...", number * (1.0 + shear_bias), shape_s)
    return SourceShear(mean=mean / total[:, None], number=total)
