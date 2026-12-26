"""Dust around foreground galaxies, which dims and reddens everything behind it.

Quasars behind galaxies are magnified by the galaxies' mass and reddened by dust
that reaches megaparsecs from them. Both effects follow the same matter, so this
module ties the dust column to the matter column of the lightcone shells:

$A_V(\\hat n) = \\Gamma\\,\\Sigma_m(\\hat n)$, with $\\Sigma_m$ the physical surface
density of matter in a shell and $\\Gamma$ (`HaloDust.av_per_sigma`) the measured
ratio of extinction to lensing mass at 1 Mpc around galaxies. In a band observed at
$\\lambda$ a shell at redshift $z$ extinguishes by $A_V\\,(0.55\\,\\mu m\\,(1+z)/\\lambda)^{\\beta}$,
because the light crosses the dust at a shorter wavelength.

- `extinction_curve`: $A(\\lambda)/A_V$ at the dust, a power law.
- `smc_extinction_curve`: the Pei (1992) fit to the Small Magellanic Cloud curve, for infrared bands.
- `shell_extinction`: $A_V$ of each shell, on maps.
- `foreground_extinction`: magnitudes of extinction in each band for sources behind the shells.

`sources.sample_sources(..., dust=...)` applies the last to each galaxy before noise
and selection, beside the magnification.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

from ..cosmology import theory

__all__ = ["HaloDust", "extinction_curve", "smc_extinction_curve", "shell_extinction", "foreground_extinction"]

_RHO_CRIT = 2.77536627e-1
"""Critical density today in `h^2 Msun / pc^2 / Mpc`: a comoving column of 1 Mpc at the critical density."""

_PEI92_SMC = np.array([
    [185.0, 0.042, 90.0, 2.0],
    [27.0, 0.08, 5.50, 4.0],
    [0.005, 0.22, -1.95, 2.0],
    [0.010, 9.7, -1.95, 2.0],
    [0.012, 18.0, -1.80, 2.0],
    [0.030, 25.0, 0.0, 2.0],
])
"""Pei (1992), Table 4, SMC: amplitude, wavelength (micron), width term and index of each component."""


class HaloDust(NamedTuple):
    """Dust that traces matter.

    Attributes
    ----------
    av_per_sigma
        Rest-frame V-band extinction (mag) per physical matter surface density (Msun / pc^2).
    slope
        Power-law slope of the extinction curve; 1.25 resembles the Small Magellanic Cloud from
        0.3 to 1 micron.
    mean
        Include the extinction of the mean matter density. `False` keeps only the fluctuations,
        which is what a survey calibrated on its own sources is left with.
    """

    av_per_sigma: float | jax.Array
    slope: float | jax.Array = 1.25
    mean: bool = True


# @sc [decision:galaxies_and_survey.halo_dust_model]
def extinction_curve(wavelength_um: jax.Array | np.ndarray, slope: float | jax.Array = 1.25) -> jax.Array:
    """`A(lambda) / A_V` at the dust, `(0.55 / lambda)^slope`, for rest-frame wavelengths in microns."""
    return (0.55 / jnp.asarray(wavelength_um)) ** slope


# @sc [decision:galaxies_and_survey.halo_dust_model]
def smc_extinction_curve(wavelength_um: jax.Array | np.ndarray) -> jax.Array:
    """`A(lambda) / A_V` of the Small Magellanic Cloud, Pei (1992), for rest-frame wavelengths in microns."""
    a, lam0, b, n = _PEI92_SMC.T

    def xi(lam):
        x = lam[..., None] / lam0
        return jnp.sum(a / (x**n + x**-n + b), axis=-1)

    return xi(jnp.asarray(wavelength_um)) / xi(jnp.asarray(0.55))


# @sc [decision:galaxies_and_survey.halo_dust_model]
def _columns(shells: Sequence[theory.RadialWindow], cosmo: theory.Cosmology) -> jax.Array:
    """Physical surface density of the mean matter in each shell, Msun / pc^2."""
    out = []
    for s in shells:
        za, wa = jnp.asarray(s.za), jnp.asarray(s.wa)
        dchi = theory.C_KMS / (100.0 * cosmo.h * theory.hubble_e(cosmo, za))
        out.append(jnp.trapezoid(wa * dchi * (1.0 + za) ** 2, za))
    return _RHO_CRIT * cosmo.h**2 * cosmo.omega_m * jnp.stack(out)


def shell_extinction(
    deltas: np.ndarray | jax.Array, shells: Sequence[theory.RadialWindow], cosmo: theory.Cosmology, dust: HaloDust
) -> jax.Array:
    """Rest-frame V-band extinction of each shell in magnitudes.

    Parameters
    ----------
    deltas
        Matter overdensity of each shell, `(S, *map)`.
    shells
        Radial windows of the shells, normalised to one at their peak or plateau.
    cosmo
        Cosmology that sets the mean matter column.
    dust
        Dust-to-matter ratio, extinction curve and treatment of the mean.

    Returns
    -------
    `(S, *map)`; differentiable in `deltas` and in the numbers of `dust` and `cosmo`.
    """
    deltas = jnp.asarray(deltas)
    column = _columns(shells, cosmo).reshape((-1,) + (1,) * (deltas.ndim - 1))
    return dust.av_per_sigma * column * (deltas + (1.0 if dust.mean else 0.0))


def foreground_extinction(
    a_v: np.ndarray | jax.Array,
    shells: Sequence[theory.RadialWindow],
    ra: np.ndarray,
    dec: np.ndarray,
    z: np.ndarray,
    wavelength_um: Sequence[float] | np.ndarray,
    slope: float = 1.25,
    curve: Callable[[np.ndarray], jax.Array] | None = None,
) -> np.ndarray:
    """Extinction in each observed band of sources behind the shells, in magnitudes, `(N, B)`.

    A source sees the whole of every shell in front of it and the fraction of its own shell
    that lies in front. `a_v` holds HEALPix RING maps from `shell_extinction`; each source
    reads its nearest pixel, so the smallest resolved separation is the pixel size.
    `curve` maps rest-frame microns to `A / A_V`, for example `smc_extinction_curve`, and replaces
    the power law of index `slope`.
    """
    if curve is None:
        curve = lambda rest: extinction_curve(rest, slope)
    a_v = np.asarray(a_v)
    base = ducc0.healpix.Healpix_Base(int(round((a_v.shape[1] / 12) ** 0.5)), "RING")
    pix = base.ang2pix(np.radians(np.column_stack([90.0 - np.asarray(dec), np.asarray(ra) % 360.0])))
    lam = np.asarray(wavelength_um, dtype=np.float64)
    out = np.zeros((np.shape(z)[0], lam.shape[0]))
    for a, s in zip(a_v, shells):
        za, wa = np.asarray(s.za), np.asarray(s.wa)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (wa[1:] + wa[:-1]) * np.diff(za))])
        front = np.interp(z, za, cum / cum[-1])
        out += (front * a[pix])[:, None] * np.asarray(curve(lam / (1.0 + float(s.zeff))))
    return out
