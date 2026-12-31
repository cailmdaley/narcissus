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

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..contracts.truth import (
    Spin2Convention,
    TruthCatalog,
    _gnomonic_deproject_west_north,
    _gnomonic_project_west_north,
)
from ..cosmology.theory import RadialWindow, _membership_windows
from ..fields import lensing, sht
from . import catalog, clustering, population, shapes

__all__ = [
    "SourceShear",
    "source_shear_maps",
    "SourceCatalog",
    "sample_sources",
    "flat_patch",
    "patch_catalog",
    "truth_catalog",
]

_ARCSEC = np.pi / (180.0 * 3600.0)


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
    safe_total = jnp.where(total > 0.0, total, 1.0)
    return SourceShear(mean=jnp.where(total[:, None] > 0.0, mean / safe_total[:, None], 0.0), number=total)


# ---------------------------------------------------------------------------
# Discrete cosmology-dependent source catalogues
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceCatalog:
    """Discrete source galaxy catalogue forward-modeled from a lightcone.

    Positions, fluxes, sizes, selection, and shapes are all derived from the
    same matter shells and lensing fields, with source clustering, lensing
    deflection, and flux/size magnification each independently switchable.
    Ellipticity and shear components `(e1, e2, e1_int, e2_int, g1, g2)` are in
    the declared `spin2` convention (`"IAU"` flips the second component relative
    to `"HEALPix"`).
    """

    ra: np.ndarray
    dec: np.ndarray
    ra_true: np.ndarray
    dec_true: np.ndarray
    z: np.ndarray
    shell: np.ndarray
    population: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    e1_int: np.ndarray
    e2_int: np.ndarray
    g1: np.ndarray
    g2: np.ndarray
    kappa: np.ndarray
    magnification: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    flux_true: np.ndarray
    hlr: np.ndarray
    hlr_true: np.ndarray
    sersic_n: np.ndarray
    radius: np.ndarray
    weight: np.ndarray
    n_parent: int
    spin2: Spin2Convention
    composition: shapes.Composition
    reduced_shear: bool
    source_clustering: bool
    deflection: bool
    magnification_enabled: bool
    magnify_size: bool

    @property
    def size(self) -> int:
        return int(self.ra.shape[0])


def _empty_source_catalog(
    n_bands: int,
    n_parent: int,
    *,
    spin2: Spin2Convention,
    composition: shapes.Composition,
    reduced_shear: bool,
    source_clustering: bool,
    deflection: bool,
    magnification_enabled: bool,
    magnify_size: bool,
) -> SourceCatalog:
    e1d = np.empty(0, dtype=np.float64)
    e2d = np.empty((0, n_bands), dtype=np.float64)
    return SourceCatalog(
        ra=e1d,
        dec=e1d,
        ra_true=e1d,
        dec_true=e1d,
        z=e1d,
        shell=np.empty(0, dtype=np.int32),
        population=np.empty(0, dtype=np.int32),
        e1=e1d,
        e2=e1d,
        e1_int=e1d,
        e2_int=e1d,
        g1=e1d,
        g2=e1d,
        kappa=e1d,
        magnification=e1d,
        flux=e2d,
        flux_err=e2d,
        flux_true=e2d,
        hlr=e1d,
        hlr_true=e1d,
        sersic_n=e1d,
        radius=e1d,
        weight=e1d,
        n_parent=n_parent,
        spin2=spin2,
        composition=composition,
        reduced_shear=reduced_shear,
        source_clustering=source_clustering,
        deflection=deflection,
        magnification_enabled=magnification_enabled,
        magnify_size=magnify_size,
    )


def sample_sources(
    deltas: np.ndarray | jax.Array,
    kappa_alm: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    key: jax.Array,
    *,
    tables: population.SedTables,
    params: population.GalaxyParams | None = None,
    detection_band: str = "cfht_megacam-r",
    mag_limit: float = 24.5,
    draw_mag_margin: float = 1.0,
    noise: population.NoiseModel | None = None,
    select: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None,
    source_clustering: bool = True,
    bias: clustering.ShellParam = 1.0,
    pop_bias: tuple[clustering.ShellParam, clustering.ShellParam] | None = None,
    bias_model: clustering.BiasModel = "linear",
    deflection: bool = True,
    magnification: bool = True,
    magnify_size: bool = True,
    reduced_shear: bool = True,
    composition: shapes.Composition = "seitz_schneider",
    spin2: Spin2Convention | str = Spin2Convention.IAU,
    shape_noise: bool = True,
    visibility: np.ndarray | jax.Array | None = None,
    delta_alm: np.ndarray | jax.Array | None = None,
    deflection_alm: np.ndarray | jax.Array | None = None,
    ia_alm: np.ndarray | jax.Array | None = None,
    density_scale: float = 1.0,
    max_magnification: float = 100.0,
    n_iter: int = 3,
    nthreads: int = 1,
) -> SourceCatalog:
    """Draw a discrete cosmology-dependent source galaxy catalogue from a lightcone.

    Composes `galaxies.population`, `galaxies.clustering`, and `galaxies.catalog`
    into a single forward model where the source sample itself responds to the
    lightcone's matter and lensing fields:

    1. **Parent positions and redshifts (`source_clustering`):** computes the
       blue and red redshift distributions down to `mag_limit + draw_mag_margin`
       via `population.galaxy_nz` and draws discrete galaxies from `deltas`
       using `clustering.sample_galaxies` with `bias` (or `pop_bias=(b_blue,
       b_red)`), or unclustered (`bias=0`) when `source_clustering=False`.
    2. **Intrinsic properties:** assigns multi-band fluxes, half-light radii,
       Sérsic indices, and intrinsic ellipticities at each galaxy's redshift via
       `population.sample_galaxy_properties`.
    3. **Lensing (`deflection`):** evaluates convergence, shear, and
       magnification `mu = 1 / ((1 - kappa)^2 - |gamma|^2)` at each galaxy's
       own redshift via `clustering.lens_galaxies`. When `deflection=True`,
       positions are deflected to observed coordinates `theta` solving
       `beta = exp_theta(-alpha(theta))`, which automatically introduces the
       geometric `1 / mu` surface-density dilution and evaluates shear at the
       observed sky position; when `deflection=False`, positions stay at `beta`.
    4. **Magnification and selection (`magnification`, `magnify_size`):** when
       `magnification=True`, scales intrinsic fluxes by `mu` and (if
       `magnify_size=True`) half-light radii by `sqrt(mu)` before passing the
       parent catalogue through `population.observe` (if `noise` is provided)
       and `select`.
    5. **Shear composition:** composes intrinsic ellipticities (plus optional
       per-shell `ia_alm`) with the per-galaxy reduced shear `gamma / (1 - kappa)`
       (or `gamma`) via `shapes.compose_ellipticity` in the declared `spin2`
       convention.

    Because the PRNG sub-keys for parent draws, intrinsic properties, and
    photometric noise are split independently of `deflection`, `magnification`,
    and `magnify_size`, toggling those switches with the same `key` acts on the
    exact same parent galaxies and noise realizations (common random numbers).

    Parameters
    ----------
    deltas
        Matter overdensity HEALPix RING shells, shape `(S, npix)`.
    kappa_alm
        Born convergence harmonic coefficients per shell, shape `(S, nalm)`.
    shells
        The `S` radial windows of the lightcone.
    key
        Explicit JAX PRNG key.
    tables
        Precomputed `population.SedTables` containing `detection_band`.
    params
        `population.GalaxyParams`; defaults to `population.default_params().galaxies`.
    detection_band
        Bandpass name in `tables.bands` used for the parent depth limit and
        default selection cut.
    mag_limit
        Nominal AB magnitude limit in `detection_band`.
    draw_mag_margin
        Extra depth (mag) drawn in the parent population so magnified faint
        galaxies are complete across the selection cut.
    noise
        Optional `population.NoiseModel` for aperture photometry, flux noise,
        and PSF-convolved measured radii. If `None`, noiseless fluxes and true
        half-light radii are passed to `select`.
    select
        Optional callable `select(obs) -> mask_or_weight` receiving a dict with
        keys `"flux"`, `"flux_err"`, `"mag"`, `"snr"`, `"hlr"`, `"sersic_n"`,
        `"radius"`, `"z"`, `"population"`, `"ra"`, `"dec"`, `"kappa"`,
        `"magnification"`.
        Returns either a boolean mask `(N,)` or nonnegative weights `(N,)`.
        Defaults to `(flux[:, det] > 0) & (mag[:, det] < mag_limit)`.
    source_clustering
        If `True` (default), sources trace `deltas` with `bias` / `pop_bias`;
        if `False`, sources are drawn unclustered (`bias=0`).
    bias
        Source galaxy bias when `source_clustering=True` and `pop_bias` is
        `None` (scalar, callable `b(z)`, or length-`S` array).
    pop_bias
        Optional `(bias_blue, bias_red)` pair overriding `bias` for the two
        galaxy populations.
    bias_model
        Bias model passed to `clustering.sample_galaxies` (`"linear"`,
        `"loglinear"`, `"quadratic"`, or callable).
    deflection
        If `True` (default), deflect galaxy positions via `clustering.lens_galaxies`.
    magnification
        If `True` (default), multiply intrinsic fluxes by `mu` (and sizes by
        `sqrt(mu)` when `magnify_size=True`) before observation and selection.
    magnify_size
        If `True` (default), scale half-light radii by `sqrt(mu)` when
        `magnification=True`. Set `False` to isolate flux-only magnification.
    reduced_shear
        If `True` (default), compose shapes with `g = gamma / (1 - kappa)`;
        otherwise use `g = gamma`.
    composition
        `"seitz_schneider"` (default) or `"linear"`.
    spin2
        Spin-2 sign convention: `"IAU"` (default) or `"HEALPix"`.
    shape_noise
        If `True` (default), include intrinsic ellipticities from `population`;
        if `False`, set intrinsic ellipticities to zero for noiseless signal
        studies.
    visibility
        Optional HEALPix RING visibility mask in `[0, 1]`, shape `(npix,)`.
        Applied when drawing source-plane positions `(ra_true, dec_true)` before
        deflection; pad small patch masks by a few arcminutes if exact deflected
        boundary completeness is needed.
    delta_alm
        Optional shell overdensity `alm` `(S, nalm)` for exact off-grid
        sub-pixel positions in `clustering.sample_galaxies`.
    deflection_alm
        Optional spin-1 deflection `alm` `(S, 2, nalm)` overriding the Born
        gradient in `clustering.lens_galaxies`.
    ia_alm
        Optional per-shell spin-2 `[E, B]` intrinsic-alignment `alm`
        `(S, 2, nalm)` in HEALPix convention, evaluated at each selected
        galaxy's position and redshift.
    density_scale
        Optional multiplicative scale applied to the parent surface density
        (default `1.0`). Useful for fast scaled-density signal tests.
    max_magnification
        Upper safety cap on `mu` for rare near-caustic lognormal pixels.
    n_iter
        Fixed-point iterations for spherical deflection inversion.
    nthreads
        CPU threads for `ducc0` and `clustering.sample_galaxies`.

    Returns
    -------
    SourceCatalog
    """
    conv = Spin2Convention.parse(spin2)
    sign = -1.0 if conv is Spin2Convention.IAU else 1.0
    gal_params = population.default_params().galaxies if params is None else params
    det_idx = tables.bands.index(detection_band)
    n_bands = len(tables.bands)
    mag_draw = float(mag_limit) + float(draw_mag_margin)

    k_blue, k_red, k_prop, k_obs = jax.random.split(key, 4)
    z_tab = np.asarray(tables.z, dtype=np.float64)
    nz_pop = np.asarray(
        population.galaxy_nz(gal_params, tables, mag_limit=mag_draw, band=detection_band),
        dtype=np.float64,
    )

    if source_clustering:
        biases = (bias, bias) if pop_bias is None else pop_bias
    else:
        biases = (0.0, 0.0)
    b_model = bias_model if source_clustering else "linear"

    ra_parts: list[np.ndarray] = []
    dec_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    sh_parts: list[np.ndarray] = []
    pop_parts: list[np.ndarray] = []

    mem_shells = _membership_windows(shells)
    for p_idx, (k_p, b_p) in enumerate(((k_blue, biases[0]), (k_red, biases[1]))):
        ngal_p = 0.0
        for sh in mem_shells:
            z_s, nz_s = clustering.restrict_nz(z_tab, nz_pop[p_idx], sh)
            ngal_p += float(np.trapezoid(nz_s, z_s))
        ngal_p *= float(density_scale)
        if ngal_p <= 0.0:
            continue
        cat_p = clustering.sample_galaxies(
            deltas,
            mem_shells,
            z_tab,
            nz_pop[p_idx],
            ngal_p,
            k_p,
            bias=b_p,
            bias_model=b_model,
            visibility=visibility,
            delta_alm=delta_alm if source_clustering else None,
            nthreads=nthreads,
        )
        if cat_p.size == 0:
            continue
        ra_parts.append(cat_p.ra)
        dec_parts.append(cat_p.dec)
        z_parts.append(cat_p.z)
        sh_parts.append(cat_p.shell)
        pop_parts.append(np.full(cat_p.size, p_idx, dtype=np.int32))

    if not ra_parts:
        return _empty_source_catalog(
            n_bands,
            0,
            spin2=conv,
            composition=composition,
            reduced_shear=reduced_shear,
            source_clustering=source_clustering,
            deflection=deflection,
            magnification_enabled=magnification,
            magnify_size=magnify_size,
        )

    ra_true = np.concatenate(ra_parts)
    dec_true = np.concatenate(dec_parts)
    z_all = np.concatenate(z_parts)
    shell_all = np.concatenate(sh_parts)
    pop_all = np.concatenate(pop_parts)
    n_parent = int(ra_true.shape[0])

    # Intrinsic properties at each galaxy's redshift (clip to tables.z support)
    z_clip = np.clip(z_all, float(z_tab[0]), float(z_tab[-1]))
    props = population.sample_galaxy_properties(
        gal_params,
        tables,
        jnp.asarray(z_clip),
        jnp.asarray(pop_all),
        k_prop,
        mag_limit=mag_draw,
        band=detection_band,
    )
    flux_true = np.asarray(props.flux, dtype=np.float64)
    hlr_true = np.asarray(props.hlr, dtype=np.float64)
    sersic_n_all = np.asarray(props.sersic_n, dtype=np.float64)
    e1_int_all = np.asarray(props.e1, dtype=np.float64) if shape_noise else np.zeros(n_parent, dtype=np.float64)
    e2_int_all = np.asarray(props.e2, dtype=np.float64) if shape_noise else np.zeros(n_parent, dtype=np.float64)

    # Lensing at each galaxy's own redshift (with or without deflection)
    lensed = clustering.lens_galaxies(
        ra_true,
        dec_true,
        z_all,
        kappa_alm,
        shells,
        deflection_alm=deflection_alm,
        spin2=conv,
        deflect=deflection,
        n_iter=n_iter,
        nthreads=nthreads,
    )
    mu_raw = lensed.magnification
    mu = np.where(
        np.isfinite(mu_raw) & (mu_raw > 0.0),
        np.clip(mu_raw, 0.05, float(max_magnification)),
        float(max_magnification),
    )

    if magnification:
        flux_mag = flux_true * mu[:, None]
        hlr_mag = hlr_true * np.sqrt(mu) if magnify_size else hlr_true
    else:
        flux_mag = flux_true
        hlr_mag = hlr_true

    if noise is not None:
        obs = population.observe(
            jnp.asarray(flux_mag),
            jnp.asarray(hlr_mag),
            k_obs,
            noise,
            detection_band=det_idx,
        )
        flux_obs = np.asarray(obs.flux, dtype=np.float64)
        flux_err = np.asarray(obs.flux_err, dtype=np.float64)
        radius_obs = np.asarray(obs.radius, dtype=np.float64)
        snr = np.where(flux_err > 0.0, flux_obs / np.where(flux_err > 0.0, flux_err, 1.0), np.inf)
    else:
        flux_obs = flux_mag
        flux_err = np.zeros_like(flux_mag)
        radius_obs = hlr_mag
        snr = np.where(flux_obs > 0.0, np.inf, 0.0)

    mag_obs = np.where(flux_obs > 0.0, 22.5 - 2.5 * np.log10(np.maximum(flux_obs, 1e-30)), np.inf)

    if select is None:
        sel_raw = (flux_obs[:, det_idx] > 0.0) & (mag_obs[:, det_idx] < float(mag_limit))
    else:
        obs_dict: dict[str, np.ndarray] = {
            "flux": flux_obs,
            "flux_err": flux_err,
            "mag": mag_obs,
            "snr": snr,
            "hlr": hlr_mag,
            "sersic_n": sersic_n_all,
            "radius": radius_obs,
            "z": z_all,
            "population": pop_all,
            "ra": lensed.ra,
            "dec": lensed.dec,
            "kappa": lensed.kappa,
            "magnification": mu,
        }
        sel_raw = np.asarray(select(obs_dict))

    if sel_raw.dtype == bool:
        keep = sel_raw
        weight_sel = np.ones(int(np.count_nonzero(keep)), dtype=np.float64)
    else:
        w_all = sel_raw.astype(np.float64, copy=False)
        keep = w_all > 0.0
        weight_sel = w_all[keep]

    if not np.any(keep):
        return _empty_source_catalog(
            n_bands,
            n_parent,
            spin2=conv,
            composition=composition,
            reduced_shear=reduced_shear,
            source_clustering=source_clustering,
            deflection=deflection,
            magnification_enabled=magnification,
            magnify_size=magnify_size,
        )

    ra_sel = lensed.ra[keep]
    dec_sel = lensed.dec[keep]
    z_sel = z_all[keep]
    kap_sel = lensed.kappa[keep]
    g1_sel = lensed.gamma1[keep].copy()
    g2_sel = lensed.gamma2[keep].copy()
    if reduced_shear:
        inv_1mk = 1.0 / (1.0 - kap_sel)
        g1_sel = g1_sel * inv_1mk
        g2_sel = g2_sel * inv_1mk

    e1_int_sel = e1_int_all[keep]
    e2_int_sel = e2_int_all[keep]
    if ia_alm is not None:
        ia_np = np.asarray(ia_alm)
        # Evaluate intrinsic alignments at the true (source-plane) positions beta;
        # lensing then transports the intrinsic shape to the observed position theta.
        g_ia = clustering._interpolate_shells(
            lambda i: (2, ia_np[i]),
            shells,
            ra_true[keep],
            dec_true[keep],
            z_sel,
            2,
            nthreads,
        )
        e1_comp = e1_int_sel + g_ia[0]
        e2_comp = e2_int_sel + sign * g_ia[1]
    else:
        e1_comp = e1_int_sel
        e2_comp = e2_int_sel

    e1_obs, e2_obs = shapes.compose_ellipticity(
        jnp.asarray(e1_comp),
        jnp.asarray(e2_comp),
        jnp.asarray(g1_sel),
        jnp.asarray(g2_sel),
        composition=composition,
    )

    return SourceCatalog(
        ra=ra_sel,
        dec=dec_sel,
        ra_true=ra_true[keep],
        dec_true=dec_true[keep],
        z=z_sel,
        shell=shell_all[keep],
        population=pop_all[keep],
        e1=np.asarray(e1_obs, dtype=np.float64),
        e2=np.asarray(e2_obs, dtype=np.float64),
        e1_int=e1_int_sel,
        e2_int=e2_int_sel,
        g1=g1_sel,
        g2=g2_sel,
        kappa=kap_sel,
        magnification=mu[keep],
        flux=flux_obs[keep],
        flux_err=flux_err[keep],
        flux_true=flux_true[keep],
        hlr=hlr_mag[keep],
        hlr_true=hlr_true[keep],
        sersic_n=sersic_n_all[keep],
        radius=radius_obs[keep],
        weight=weight_sel,
        n_parent=n_parent,
        spin2=conv,
        composition=composition,
        reduced_shear=reduced_shear,
        source_clustering=source_clustering,
        deflection=deflection,
        magnification_enabled=magnification,
        magnify_size=magnify_size,
    )


# ---------------------------------------------------------------------------
# Handoff to image simulators
# ---------------------------------------------------------------------------


def _to_patch_axes(ra: np.ndarray, dec: np.ndarray, ra0: float, dec0: float) -> np.ndarray:
    """Phase that turns a (West, North) vector `v_west + i v_north` at `(ra, dec)` onto the axes of the patch.

    Local north converges toward the pole, so away from the centre it is not the +y axis. The
    angle is that of parallel transport along the great circle to the centre. A spin-2 quantity
    turns by the phase squared.
    """
    half_dra = 0.5 * np.radians(ra - ra0)
    dec, dec0 = np.radians(dec), np.radians(dec0)
    half = np.arctan(np.tan(half_dra) * np.sin(0.5 * (dec + dec0)) / np.cos(0.5 * (dec - dec0)))
    return np.exp(-2j * half)


def flat_patch(
    kappa_alm: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    ra0: float,
    dec0: float,
    shape: tuple[int, int],
    grid_scale_arcsec: float,
    *,
    deltas: np.ndarray | jax.Array | None = None,
    delta_alm: np.ndarray | jax.Array | None = None,
    nthreads: int = 1,
) -> dict[str, np.ndarray | float]:
    """Matter and lensing fields of a lightcone on a flat grid, for a flat-sky image simulator.

    The grid is the gnomonic projection about `(ra0, dec0)`, with +x west and +y north at the
    centre, and pixel `(0, 0)` at `(origin_x_arcsec, origin_y_arcsec)`. The fields are those of
    `clustering.lens_galaxies`, synthesised from their harmonic coefficients at each grid point,
    with vectors and shears turned from local west and north onto the axes of the grid. In grid
    coordinates `beta = theta - alpha`, `div alpha = 2 kappa`, `curl alpha = 0`,
    `gamma1 = (d_x alpha_x - d_y alpha_y) / 2` and `gamma2 = (d_y alpha_x + d_x alpha_y) / 2`.
    These hold to 1% rms on patches up to 8 degrees on a side. On a lightcone at `lmax = 1024` the
    residual is 0.3% at 8 degrees, 0.7% at 12 and 1.2% at 16, at declinations 0 to 75
    (`validation/validate_source_patch.py`); a field with more power on large scales
    (`C_l ~ l^-2`) reaches 0.8% at 8 degrees and 1.4% at 12.

    Parameters
    ----------
    kappa_alm
        Born convergence of sources at each shell's `zeff`, `(S, nalm)`, as for `sample_sources`.
        A monopole stays in `kappa`; no deflection corresponds to it.
    shells
        The `S` radial windows of the lightcone.
    ra0, dec0
        Tangent point in degrees, at the centre of the grid.
    shape
        `(ny, nx)`.
    grid_scale_arcsec
        Grid spacing.
    deltas, delta_alm
        Matter overdensity as HEALPix RING shells `(S, npix)`, or as their coefficients
        `(S, nalm)`. Pass one; `deltas` are analysed to the band limit of `kappa_alm`.

    Returns
    -------
    dict
        `z_edges` `(S + 1,)`, where neighbouring windows cross; `z_mid` `(S,)`, halfway between
        edges; `z_src` `(S,)`, each shell's `zeff`, the source redshift of its lensing fields;
        `delta_shells`, `kappa`, `gamma1`, `gamma2`, `alpha_x`, `alpha_y`, each `(S, ny, nx)`,
        with `alpha` in arcsec; `grid_scale_arcsec`, `origin_x_arcsec` and `origin_y_arcsec`.
        For the windows of `theory.linear_windows`, linear interpolation in `z_src` gives a
        galaxy the lensing of `clustering.lens_galaxies`.
    """
    kappa_alm = np.asarray(kappa_alm)
    lmax = sht.alm_size_to_lmax(kappa_alm.shape[-1])
    if delta_alm is None:
        delta_alm = [lensing.kappa_to_alm(jnp.asarray(d), lmax=lmax, nthreads=nthreads) for d in deltas]

    ny, nx = shape
    origin_x, origin_y = -0.5 * (nx - 1) * grid_scale_arcsec, -0.5 * (ny - 1) * grid_scale_arcsec
    x, y = np.meshgrid(origin_x + grid_scale_arcsec * np.arange(nx), origin_y + grid_scale_arcsec * np.arange(ny))
    ra, dec = _gnomonic_deproject_west_north(x.ravel() * _ARCSEC, y.ravel() * _ARCSEC, ra0, dec0)
    turn = _to_patch_axes(ra, dec, ra0, dec0)

    shear_fl, defl_fl = clustering._born_factors(lmax)
    out = {k: np.empty((len(shells), ny, nx)) for k in ("delta_shells", "kappa", "gamma1", "gamma2", "alpha_x", "alpha_y")}
    for i, k_lm in enumerate(kappa_alm):
        def at(spin, *alm):
            return clustering._synthesis_at(np.stack(alm), spin, ra, dec, nthreads)

        zero = np.zeros_like(k_lm)
        south, east = at(1, defl_fl * k_lm, zero)
        g1, g2_healpix = at(2, shear_fl * k_lm, zero)
        alpha = -(east + 1j * south) * turn / _ARCSEC
        gamma = (g1 - 1j * g2_healpix) * turn**2
        fields = (at(0, np.asarray(delta_alm[i]))[0], at(0, k_lm)[0], gamma.real, gamma.imag, alpha.real, alpha.imag)
        for name, values in zip(out, fields):
            out[name][i] = values.reshape(ny, nx)

    lo, hi = (np.array([float(sh.za[j]) for sh in shells]) for j in (0, -1))
    z_edges = np.concatenate([lo[:1], 0.5 * (hi[:-1] + lo[1:]), hi[-1:]])
    return {
        "z_edges": z_edges,
        "z_mid": 0.5 * (z_edges[:-1] + z_edges[1:]),
        "z_src": np.array([float(sh.zeff) for sh in shells]),
        **out,
        "grid_scale_arcsec": float(grid_scale_arcsec),
        "origin_x_arcsec": origin_x,
        "origin_y_arcsec": origin_y,
    }


def _unlensed_shape(cat: SourceCatalog) -> tuple[np.ndarray, np.ndarray]:
    """Shape before lensing, including the intrinsic alignment that `e1_int, e2_int` leave out."""
    return shapes.compose_ellipticity(cat.e1, cat.e2, -cat.g1, -cat.g2, composition=cat.composition)


def patch_catalog(cat: SourceCatalog, ra0: float, dec0: float) -> dict[str, np.ndarray | bool]:
    """The galaxies of `cat` in the tangent coordinates, axes and units of `flat_patch`.

    `x_true, y_true` and `x_obs, y_obs` are positions before and after deflection, in arcsec.
    Every galaxy is kept, whether or not it falls on a grid: deflection carries galaxies across its
    edge. All must lie within 90 degrees of the tangent point.
    `g1, g2` are the catalogue's: the reduced shear if `reduced_shear`, which is returned too,
    and the shear otherwise. They, `e1_int, e2_int` and `e1, e2` are IAU components on the axes
    of the patch, turned from local north by the same angle as the fields. `e1_int, e2_int` is
    the shape that the shear acts on, intrinsic alignment included.

    `flux` and `hlr` are already magnified, and `flux` carries the catalogue's noise. A
    simulator that applies `mu` itself needs `flux_true` and `hlr_true`.
    """
    sign = 1.0 if cat.spin2 is Spin2Convention.IAU else -1.0
    turn_obs = _to_patch_axes(cat.ra, cat.dec, ra0, dec0)
    x_true, y_true = _gnomonic_project_west_north(cat.ra_true, cat.dec_true, ra0, dec0)
    x_obs, y_obs = _gnomonic_project_west_north(cat.ra, cat.dec, ra0, dec0)
    out = {
        "x_true": x_true / _ARCSEC, "y_true": y_true / _ARCSEC,
        "x_obs": x_obs / _ARCSEC, "y_obs": y_obs / _ARCSEC,
        "z": cat.z, "kappa": cat.kappa, "mu": cat.magnification,
        "flux": cat.flux, "hlr": cat.hlr, "flux_true": cat.flux_true, "hlr_true": cat.hlr_true,
        "reduced_shear": cat.reduced_shear,
    }
    for names, (c1, c2) in (
        (("g1", "g2"), (cat.g1, cat.g2)),
        (("e1_int", "e2_int"), _unlensed_shape(cat)),
        (("e1", "e2"), (cat.e1, cat.e2)),
    ):
        turned = (c1 + 1j * sign * c2) * turn_obs**2
        out[names[0]], out[names[1]] = turned.real, turned.imag
    return out


def truth_catalog(cat: SourceCatalog, *, bands: Sequence[str]) -> TruthCatalog:
    """The galaxies of `cat` as the `TruthCatalog` that `images.injection` draws, each with its own lensing.

    Injection magnifies fluxes and sizes itself, from `(gamma1, gamma2, kappa)`, so the truth
    holds `flux_true` and `hlr_true`, not the magnified and noisy `flux` and `hlr`. Positions are
    the deflected ones, because injection moves nothing. `gamma1, gamma2` are the shear, not
    `cat.g1, cat.g2` when those are reduced: injection divides by `1 - kappa`. `bands` names the
    columns of `cat.flux`, in the order of `SedTables.bands`.

    Injection always applies the reduced shear, with the exact composition of ellipticities. Pass
    it `apply_lensing_mu=False` to draw a catalogue made with `magnification=False`. A catalogue
    made with `magnify_size=False`, `reduced_shear=False` or `composition="linear"` is not drawn as
    it stands: injection enlarges every galaxy by `sqrt(mu)`. Selection weights other than one are
    dropped. A galaxy beyond a caustic, `(1 - kappa)^2 < |gamma|^2`, whose `mu` `sample_sources`
    caps, makes injection fail: remove it first. The truth has
    only the galaxies that `sample_sources` selected; to draw the fainter ones under them as well,
    sample with a `select` that keeps every galaxy.
    """
    to_shear = 1.0 - cat.kappa if cat.reduced_shear else 1.0
    e1, e2 = _unlensed_shape(cat)
    unused = np.full(cat.size, np.nan)
    galaxies = population.Population(
        object_type=np.zeros(cat.size, dtype=np.uint8),  # ObjectType.GALAXY
        population=cat.population,
        z=cat.z,
        abs_mag=unused,
        flux=cat.flux_true,
        hlr=cat.hlr_true,
        sersic_n=cat.sersic_n,
        e1=e1,
        e2=e2,
        log_sed=unused,
        log_r50=unused,
        star_type=unused,
    )
    return population.truth_catalog(
        galaxies, cat.ra, cat.dec, bands=bands,
        gamma1=cat.g1 * to_shear, gamma2=cat.g2 * to_shear, kappa=cat.kappa, spin2=cat.spin2,
    )
