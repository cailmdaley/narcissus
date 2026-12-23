"""Photometric selection: how observing conditions imprint on a galaxy sample.

A photometric galaxy sample is never selected uniformly. Galactic dust dims
fluxes, stars hide galaxies and contaminate the sample, and the depth and
seeing of the imaging decide what is detected and how noisy its photometry
is. This module forward-models those effects at three levels:

**Template contamination.** The observed density is the true density modulated
by a function of survey-property maps ("templates"): linear, exponential,
quadratic or product forms (`template_selection`), stellar obscuration
(`stellar_obscuration`) and an additive, unclustered stellar population
(`observed_density`). Every function is differentiable in its coefficients.

**Physically derived selection.** Given a galaxy population (intrinsic
magnitudes, sizes, redshifts) and the conditions at a position (extinction,
depth, seeing), `observe_fluxes` draws the observed photometry and
`selection_function` computes the expected fraction of the population a cut
keeps, and the redshift distribution of what it keeps, pixel by pixel; the
observation model is an argument, so a learned transfer function can replace
the Gaussian photometry. The
selection is then a consequence of the conditions rather than a fitted
coefficient, and the redshift distribution varies across the footprint.

**Spectra, mocks and randoms.** `shell_visibility` turns a spatially varying
redshift distribution into per-shell visibilities for
`clustering.sample_galaxies`; `overdensity_weights` and `expected_cls` give the
exact expected pseudo-spectrum of the selected sample, cross-terms included;
`apply_selection`, `sample_randoms` and `organised_visibility` thin catalogues
and draw randoms that know the selection.

Conventions: HEALPix maps are RING ordered; fluxes are in nanomaggies
(`m_AB = 22.5 - 2.5 log10 F`); depths are point-source limiting magnitudes at
signal-to-noise `snr`; sizes are half-light radii and PSF sizes are FWHM, both
in arcsec; densities are per square degree.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
import math
from typing import Any, Literal, NamedTuple

import ducc0
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float
import numpy as np

from ..fields import lognormal, sht
from ..galaxies import clustering, population
from ..cosmology.theory import RadialWindow

__all__ = [
    "standardize_templates",
    "template_selection",
    "stellar_obscuration",
    "observed_density",
    "pixel_values",
    "flux_error",
    "resolution",
    "observe_fluxes",
    "observe_photometry",
    "magnitude",
    "noise_from_maps",
    "MagnificationResponse",
    "magnification_response",
    "selection_function",
    "prepare_sample_cache",
    "selected_sample",
    "shell_visibility",
    "overdensity_weights",
    "expected_cls",
    "apply_selection",
    "sample_randoms",
    "organised_visibility",
]

Observer = Callable[[Mapping[str, Any], Mapping[str, Any], Any], Mapping[str, Any]]
Cut = Callable[[Any], Float[Array, "..."]]

# @sc [decision:observe_and_transfer.variable_depth_mode_coupling]
_FWHM_TO_HLR = 0.5  # Gaussian: half-light radius = FWHM / 2


# ---------------------------------------------------------------------------
# Template contamination
# ---------------------------------------------------------------------------


def standardize_templates(templates: ArrayLike, mask: ArrayLike) -> Array:
    """Standardize template maps to zero mean and unit variance over a footprint.

    Parameters
    ----------
    templates
        Survey-property maps, shape `(K, npix)` (any units).
    mask
        Footprint weights in `[0, 1]`, shape `(npix,)`; moments are
        mask-weighted.

    Returns
    -------
    `(K, npix)` standardized templates, zero outside the footprint.
    Differentiable.
    """
    t = jnp.asarray(templates)
    m = jnp.asarray(mask, dtype=t.dtype)
    wsum = jnp.sum(m)
    mean = jnp.sum(t * m, axis=-1, keepdims=True) / wsum
    var = jnp.sum((t - mean) ** 2 * m, axis=-1, keepdims=True) / wsum
    pos_var = var > 0
    safe_std = jnp.sqrt(jnp.where(pos_var, var, 1.0))
    return jnp.where((m > 0) & pos_var, (t - mean) / safe_std, 0.0)


def template_selection(
    templates: ArrayLike,
    linear: ArrayLike,
    *,
    quadratic: ArrayLike | None = None,
    form: Literal["linear", "exponential", "product"] = "linear",
) -> Array:
    """Multiplicative selection `S(n)` from template maps.

    With per-template terms `p_k = a_k t_k + q_k t_k^2`, the three forms are

    - `"linear"`: `S = 1 + sum_k p_k` (DES Y1 and Y3 linear weights),
    - `"exponential"`: `S = exp(sum_k p_k)` (log-linear regression),
    - `"product"`: `S = prod_k (1 + p_k)` (BOSS and DES product weights).

    The observed density is `n_bar * S * (1 + delta)`, so `S` multiplies the
    clustering signal as well as adding a template-shaped offset.

    Parameters
    ----------
    templates
        Template maps `t_k`, shape `(K, npix)`; usually standardized.
    linear
        Linear coefficients `a_k`, shape `(K,)`.
    quadratic
        Optional quadratic coefficients `q_k`, shape `(K,)`.
    form
        Functional form, as above.

    Returns
    -------
    `(npix,)` selection. Differentiable in coefficients and templates.
    """
    t = jnp.asarray(templates)
    p = jnp.asarray(linear, dtype=t.dtype)[:, None] * t
    if quadratic is not None:
        p = p + jnp.asarray(quadratic, dtype=t.dtype)[:, None] * t**2
    if form == "linear":
        return 1.0 + jnp.sum(p, axis=0)
    if form == "exponential":
        return jnp.exp(jnp.sum(p, axis=0))
    if form == "product":
        return jnp.prod(1.0 + p, axis=0)
    raise ValueError(f"form must be 'linear', 'exponential' or 'product'; got {form!r}")


def stellar_obscuration(star_density: ArrayLike, mask_area: ArrayLike) -> Array:
    """Fraction of area left unmasked by stars, `exp(-sum_m n_m A_m)`.

    Stars placed as a Poisson process with surface density `n_m` per
    magnitude bin `m`, each masking a disc of area `A_m`, leave a fraction
    `exp(-sum_m n_m A_m)` of the sky uncovered.

    Parameters
    ----------
    star_density
        Stellar density in deg^-2, shape `(npix,)` or `(M, npix)` for `M`
        magnitude bins.
    mask_area
        Masked area per star in deg^2: scalar, or `(M,)` matching the bins.

    Returns
    -------
    `(npix,)` unmasked fraction in `(0, 1]`. Differentiable.
    """
    n = jnp.asarray(star_density)
    a = jnp.asarray(mask_area, dtype=n.dtype)
    if n.ndim == 1:
        return jnp.exp(-a * n)
    return jnp.exp(-jnp.tensordot(a, n, axes=(0, 0)))


def observed_density(
    selection: ArrayLike,
    *,
    nbar: ArrayLike,
    delta: ArrayLike | None = None,
    star_density: ArrayLike | None = None,
    star_fraction: ArrayLike = 0.0,
    obscuration: ArrayLike | None = None,
) -> Array:
    """Expected observed density `O * (nbar * S * (1 + delta) + f_star * n_star)`.

    Parameters
    ----------
    selection
        Multiplicative selection `S`, shape `(npix,)`.
    nbar
        Mean galaxy density before selection, deg^-2.
    delta
        Optional galaxy overdensity `delta`, shape `(npix,)`.
    star_density
        Optional stellar density `n_star` in deg^-2, shape `(npix,)`.
    star_fraction
        Fraction `f_star` of stars that pass the galaxy selection; they add
        an unclustered population with density `f_star * n_star`.
    obscuration
        Optional unmasked fraction `O` (`stellar_obscuration`), shape `(npix,)`.

    Returns
    -------
    `(npix,)` expected density in deg^-2. Differentiable.
    """
    s = jnp.asarray(selection)
    dens = nbar * s if delta is None else nbar * s * (1.0 + jnp.asarray(delta))
    if star_density is not None:
        dens = dens + star_fraction * jnp.asarray(star_density)
    if obscuration is not None:
        dens = dens * jnp.asarray(obscuration)
    return dens


def pixel_values(maps: ArrayLike, ra: ArrayLike, dec: ArrayLike) -> Array:
    """Values of HEALPix RING maps at positions `(ra, dec)` in degrees.

    Parameters
    ----------
    maps
        Maps of shape `(..., npix)`.
    ra, dec
        Positions in degrees, shape `(N,)`.

    Returns
    -------
    `(..., N)` values of the containing pixels. Differentiable in `maps`.
    """
    maps = jnp.asarray(maps)
    ipix = _pixel_index(sht.npix2nside(maps.shape[-1]), ra, dec)
    return jnp.take(maps, jnp.asarray(ipix), axis=-1)


def _pixel_index(nside: int, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    theta = np.radians(90.0 - np.asarray(dec, dtype=np.float64))
    phi = np.radians(np.asarray(ra, dtype=np.float64))
    return ducc0.healpix.Healpix_Base(int(nside), "RING").ang2pix(np.column_stack([theta, phi]))


# ---------------------------------------------------------------------------
# Physically derived selection
# ---------------------------------------------------------------------------


# @sc [decision:observe_and_transfer.variable_depth_mode_coupling]
def flux_error(
    depth: ArrayLike,
    *,
    snr: float = 5.0,
    size: ArrayLike | None = None,
    psf_fwhm: ArrayLike | None = None,
) -> Array:
    """Sky-limited flux uncertainty in nanomaggies from a limiting magnitude.

    A point source at the limiting magnitude `m_lim` has signal-to-noise
    `snr`, so `sigma_point = 10**(-0.4 (m_lim - 22.5)) / snr`. An extended
    source spreads over a larger noise-equivalent area; for a Gaussian galaxy
    of half-light radius `r` seen through a Gaussian PSF of FWHM `f`, the
    area grows by `1 + (2 r / f)**2`, so
    `sigma = sigma_point * sqrt(1 + (2 r / f)**2)`.

    Parameters
    ----------
    depth
        Point-source limiting magnitude, any shape.
    snr
        Signal-to-noise that defines the depth (5 or 10 are common).
    size
        Optional half-light radius in arcsec (broadcast against `depth`).
    psf_fwhm
        PSF FWHM in arcsec, required with `size`.

    Returns
    -------
    Flux uncertainty in nanomaggies, broadcast shape. Differentiable.
    """
    sigma = 10.0 ** (-0.4 * (jnp.asarray(depth) - 22.5)) / snr
    if size is None:
        return sigma
    ratio = 2.0 * jnp.asarray(size) / jnp.asarray(psf_fwhm)
    return sigma * jnp.sqrt(1.0 + ratio**2)


def resolution(size: ArrayLike, psf_fwhm: ArrayLike) -> Array:
    """Resolution `R = r^2 / (r^2 + (f/2)^2)` of a Gaussian galaxy in a Gaussian PSF.

    `R` is 0 for a point source and tends to 1 for a galaxy much larger than
    the PSF; cuts on `R` model star-galaxy separation and shear-catalogue
    resolution cuts, which lose compact galaxies where the seeing is poor.

    Parameters
    ----------
    size
        Half-light radius in arcsec.
    psf_fwhm
        PSF FWHM in arcsec.

    Returns
    -------
    Resolution in `[0, 1)`, broadcast shape. Differentiable.
    """
    r2 = jnp.asarray(size) ** 2
    return r2 / (r2 + (_FWHM_TO_HLR * jnp.asarray(psf_fwhm)) ** 2)


def magnitude(flux: ArrayLike, *, floor: float = 1e-4) -> Array:
    """AB magnitude `22.5 - 2.5 log10(max(F, floor))` of a flux in nanomaggies.

    Non-detections (zero or negative flux) map to the faint magnitude of
    `floor` (32.5 for the default), so they fail any magnitude limit while
    staying finite and differentiable.
    """
    return 22.5 - 2.5 * jnp.log10(jnp.maximum(jnp.asarray(flux), floor))


def noise_from_maps(
    depth: ArrayLike,
    *,
    snr: float = 5.0,
    base_noise: population.NoiseModel | None = None,
    depth_ref: ArrayLike | None = None,
    psf_fwhm: ArrayLike | None = None,
    ebv: ArrayLike | None = None,
    extinction_coeffs: ArrayLike | None = None,
    depth_scatter: ArrayLike = 0.0,
    psf_scatter: ArrayLike = 0.0,
) -> tuple[population.NoiseModel, Array]:
    """Build a per-object `population.NoiseModel` and dust transmission from sky maps.

    Turns per-object depth, seeing and reddening values (for instance queried from
    `HealpixSkyConditions` or `pixel_values`) into a `NoiseModel` ready for
    `population.observe(flux * transmission, hlr, key, noise, detection_band=...)`.
    When `depth_ref` is omitted, `sky_noise` is computed directly from absolute
    limiting magnitudes via `flux_error(depth, snr=snr)`; when `depth_ref` is
    given, `base_noise.sky_noise` is scaled by `10**(-0.4 * (depth - depth_ref))`.

    Parameters
    ----------
    depth
        Limiting magnitudes per object and band, shape `(N, B)` (or `(B,)`).
    snr
        Signal-to-noise ratio defining `depth` when `depth_ref` is ``None``.
    base_noise
        Optional template `population.NoiseModel` supplying `aperture`,
        `poisson_scale`, `radius_scale`, `radius_noise` (and `sky_noise` when
        `depth_ref` is given, or `psf_hlr` when `psf_fwhm` is omitted).
    depth_ref
        Optional reference depth per band, broadcastable to `depth`. Requires
        `base_noise`; scales `base_noise.sky_noise` relative to `depth_ref`.
    psf_fwhm
        Optional PSF FWHM in arcsec, shape `(N,)` or scalar; converted to
        Gaussian half-light radius `psf_hlr = 0.5 * psf_fwhm`.
    ebv
        Optional Galactic reddening `E(B - V)` in mag, shape `(N,)` or scalar.
        Requires `extinction_coeffs`.
    extinction_coeffs
        Per-band extinction ratios `R_b = A_b / E(B - V)`, shape `(B,)`.
    depth_scatter, psf_scatter
        Residual random log-normal scatter beyond the spatial maps (default `0`).

    Returns
    -------
    noise
        `population.NoiseModel` with per-object `sky_noise` `(N, B)` and
        `psf_hlr`.
    transmission
        Multiplicative Galactic dust transmission `10**(-0.4 * R_b * E(B-V))`,
        shape broadcast to `depth` (ones when `ebv` is ``None``).

    Differentiable in every array input.
    """
    depth_arr = jnp.asarray(depth)
    dtype = depth_arr.dtype
    n_bands = depth_arr.shape[-1] if depth_arr.ndim >= 1 else 1

    if depth_ref is not None:
        if base_noise is None:
            raise ValueError("base_noise is required when depth_ref is given.")
        ref = jnp.asarray(depth_ref, dtype=dtype)
        base_sky = jnp.asarray(base_noise.sky_noise, dtype=dtype)
        sky_noise = base_sky * (10.0 ** (-0.4 * (depth_arr - ref)))
    else:
        sky_noise = flux_error(depth_arr, snr=snr)

    if psf_fwhm is not None:
        psf_hlr = _FWHM_TO_HLR * jnp.asarray(psf_fwhm, dtype=dtype)
    elif base_noise is not None:
        psf_hlr = jnp.asarray(base_noise.psf_hlr, dtype=dtype)
    else:
        psf_hlr = jnp.asarray(0.0, dtype=dtype)

    if base_noise is not None:
        aperture = jnp.asarray(base_noise.aperture, dtype=dtype)
        poisson_scale = jnp.asarray(base_noise.poisson_scale, dtype=dtype)
        radius_scale = jnp.asarray(base_noise.radius_scale, dtype=dtype)
        radius_noise = jnp.asarray(base_noise.radius_noise, dtype=dtype)
    else:
        aperture = jnp.full((n_bands,), jnp.inf, dtype=dtype)
        poisson_scale = jnp.zeros((n_bands,), dtype=dtype)
        radius_scale = jnp.asarray(1.0, dtype=dtype)
        radius_noise = jnp.asarray(0.0, dtype=dtype)

    noise = population.NoiseModel(
        sky_noise=sky_noise,
        aperture=aperture,
        poisson_scale=poisson_scale,
        depth_scatter=jnp.asarray(depth_scatter, dtype=dtype),
        psf_hlr=psf_hlr,
        psf_scatter=jnp.asarray(psf_scatter, dtype=dtype),
        radius_scale=radius_scale,
        radius_noise=radius_noise,
    )

    if ebv is not None:
        if extinction_coeffs is None:
            raise ValueError("extinction_coeffs is required when ebv is given.")
        ebv_arr = jnp.asarray(ebv, dtype=dtype)
        coeffs = jnp.asarray(extinction_coeffs, dtype=dtype)
        transmission = 10.0 ** (-0.4 * ebv_arr[..., None] * coeffs)
    else:
        transmission = jnp.ones_like(sky_noise)

    return noise, transmission


class MagnificationResponse(NamedTuple):
    """Magnification response of selected counts to lensing convergence ``kappa``.

    Under convergence ``kappa`` (at zero shear), total fluxes scale by
    ``mu = (1 - kappa)**(-2)`` and half-light radii by ``sqrt(mu)``, while
    lensing area dilution reduces the observed surface density by ``-2 kappa``.

    Attributes
    ----------
    dlnN_dkappa
        Logarithmic count response ``d ln N / d kappa`` at ``kappa = 0``,
        scalar or shape ``(K,)`` for ``K`` tomographic bins.
    alpha
        ``0.5 * dlnN_dkappa`` (the slope ``alpha`` in
        ``1 + 2 (alpha - 1) kappa``, matching `clustering` and `sources`).
    s
        ``0.2 * dlnN_dkappa`` (the effective number-count slope ``s`` in
        ``(5 s - 2) kappa``, matching `cosmology.spectra.NumberCounts`).
    c_mag
        ``dlnN_dkappa - 2 = 2 (alpha - 1) = 5 s - 2``, the net magnification
        bias coefficient multiplying ``kappa`` in the galaxy overdensity.
    counts
        Effective selected count ``N(0)``, scalar or shape ``(K,)``.
    """

    dlnN_dkappa: jax.Array
    alpha: jax.Array
    s: jax.Array
    c_mag: jax.Array
    counts: jax.Array


def magnification_response(
    cut: Callable[[Any], Float[ArrayLike, " n ..."]],
    observe: Observer,
    c: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
    latents: Any = None,
    *,
    weights: Float[ArrayLike, " n"] | None = None,
    include_size: bool = True,
    average_draws: bool = False,
    dkappa: float | None = None,
) -> MagnificationResponse:
    """Magnification response ``d ln N / d kappa`` of a sample through an observation model and selection cut.

    Applies lensing magnification ``mu(kappa) = (1 - kappa)**(-2)`` to intrinsic
    fluxes (``flux`` / ``flux_*``), magnitudes (``mag`` / ``mag_*``) and, when
    ``include_size`` is ``True``, half-light radii (``size`` / ``hlr``) — or
    shifts ``c["kappa"]`` directly when present — passes the magnified catalogue
    through ``observe(c_k, cond, latents)`` and ``cut`` with fixed latents
    (common random numbers), and differentiates the resulting effective counts
    at ``kappa = 0``.

    With ``dkappa=None`` (default), uses exact forward-mode autodiff (`jax.jvp`),
    which requires `observe` and `cut` to be differentiable and yields the exact
    derivative for any number of tomographic bins in one forward pass. With a
    positive ``dkappa``, evaluates central finite differences at ``+/- dkappa``,
    supporting hard (non-differentiable) selection cuts.

    Parameters
    ----------
    cut
        ``cut(measured) -> weight`` returning per-object selection weights of
        shape ``(N,)`` (one sample) or ``(N, K)`` (``K`` tomographic bins).
    observe
        ``observe(c, cond, latents) -> measured`` mapping the magnified truth
        catalogue, conditions and latents to whatever `cut` consumes.
    c
        Truth catalogue mapping column names to length-``N`` arrays (for
        example ``"flux"`` or ``"mag"``, optional ``"size"`` / ``"hlr"``, or
        ``"kappa"``).
    cond
        Conditions mapping passed to `observe`.
    latents
        Explicit latent arrays held fixed across ``kappa`` (common random
        numbers). When ``average_draws=True``, each leaf has leading draw
        axis ``D`` averaged over before differentiating.
    weights
        Optional per-object population weights, shape ``(N,)``.
    include_size
        If ``True`` (default), magnify ``size`` / ``hlr`` by ``sqrt(mu)``;
        set ``False`` to isolate flux-only magnification.
    average_draws
        If ``True``, average effective counts over axis 0 of ``latents`` via
        `jax.vmap`.
    dkappa
        If ``None`` (default), compute the exact forward-mode autodiff derivative
        at ``kappa = 0``. If positive, use central finite differences at
        ``+/- dkappa``.

    Returns
    -------
    MagnificationResponse
        Differentiable with respect to `c`, `cond`, `weights` and parameters
        closed over by `observe` and `cut` when both are smooth.
    """
    first = jnp.asarray(next(iter(c.values())))
    dtype = first.dtype if jnp.issubdtype(first.dtype, jnp.floating) else jnp.float32
    w_arr = None if weights is None else jnp.asarray(weights, dtype=dtype)
    lat = {} if latents is None else latents
    has_draws = average_draws and len(jax.tree_util.tree_leaves(lat)) > 0

    def _counts(kappa: Array) -> Array:
        mu = (1.0 - kappa) ** (-2.0)
        dm = -2.5 * jnp.log10(mu)
        c_k = dict(c)
        if "kappa" in c_k:
            c_k["kappa"] = jnp.asarray(c_k["kappa"], dtype=dtype) + kappa
        else:
            for k, v in c.items():
                if k == "flux" or k.startswith("flux_"):
                    c_k[k] = mu * jnp.asarray(v, dtype=dtype)
                elif k == "mag" or k.startswith("mag_"):
                    c_k[k] = jnp.asarray(v, dtype=dtype) + dm
                elif include_size and k in ("size", "hlr"):
                    c_k[k] = jnp.sqrt(mu) * jnp.asarray(v, dtype=dtype)

        def _one_draw(lat_d: Any) -> Array:
            sel = jnp.asarray(cut(observe(c_k, cond, lat_d)), dtype=dtype)
            if w_arr is None:
                return jnp.sum(sel, axis=0)
            return jnp.tensordot(w_arr, sel, axes=(0, 0))

        if has_draws:
            return jnp.mean(jax.vmap(_one_draw)(lat), axis=0)
        return _one_draw(lat)

    kappa0 = jnp.asarray(0.0, dtype=dtype)
    if dkappa is None:
        counts0, dn_dkappa = jax.jvp(_counts, (kappa0,), (jnp.ones_like(kappa0),))
        dlnn = dn_dkappa / jnp.maximum(counts0, 1e-30)
    else:
        dk = float(dkappa)
        if dk <= 0.0:
            raise ValueError(f"dkappa must be positive, got {dkappa!r}")
        counts0 = _counts(kappa0)
        n_plus = _counts(jnp.asarray(dk, dtype=dtype))
        n_minus = _counts(jnp.asarray(-dk, dtype=dtype))
        dlnn = (n_plus - n_minus) / (2.0 * dk * jnp.maximum(counts0, 1e-30))

    return MagnificationResponse(
        dlnN_dkappa=dlnn,
        alpha=0.5 * dlnn,
        s=0.2 * dlnn,
        c_mag=dlnn - 2.0,
        counts=counts0,
    )


def _band_flux_error(depth, snr, size, psf_fwhm):
    if size is None:
        return flux_error(depth, snr=snr)
    psf = jnp.asarray(psf_fwhm)
    psf = psf[..., None] if psf.ndim and psf.shape == jnp.shape(depth)[:-1] else psf
    return flux_error(depth, snr=snr, size=jnp.asarray(size)[..., None], psf_fwhm=psf)


def observe_fluxes(
    mag: Float[ArrayLike, " n ..."],
    z_flux: Float[ArrayLike, " n ..."],
    *,
    depth: Float[ArrayLike, "..."],
    extinction: Float[ArrayLike, "..."] | None = None,
    dereddening: Float[ArrayLike, "..."] | None = None,
    snr: float = 5.0,
    size: Float[ArrayLike, " n"] | None = None,
    psf_fwhm: Float[ArrayLike, "..."] | None = None,
) -> tuple[Float[Array, " n ..."], Float[Array, " n ..."]]:
    """Map explicit unit-normal noise to observed fluxes through dust and noisy imaging.

    Each band's intrinsic magnitude is dimmed by its extinction
    `A_b = R_b E(B-V)`, and Gaussian sky noise of
    `flux_error(depth, size, psf_fwhm) * z_flux` is added. If `dereddening`
    is given, the returned fluxes and errors are corrected by it, as survey
    selections are: equal to `extinction` it undoes the dimming but not the
    extra noise, and different from it, it models dust-map errors.

    Parameters
    ----------
    mag
        Intrinsic AB magnitudes, shape `(N, B)`.
    z_flux
        Unit-normal noise draws, shape `(N, B)`.
    depth
        Point-source limiting magnitudes, broadcastable to `(N, B)`.
    extinction
        True extinction `A_b` in magnitudes, broadcastable to `(N, B)`.
    dereddening
        Extinction used to deredden, broadcastable to `(N, B)`.
    snr
        Signal-to-noise that defines `depth`.
    size
        Optional half-light radii in arcsec, shape `(N,)`.
    psf_fwhm
        PSF FWHM in arcsec, shape `(N,)`, `(B,)` or `(N, B)`; required with `size`.

    Returns
    -------
    flux, flux_err
        Observed fluxes and their uncertainties in nanomaggies, `(N, B)`.
        Differentiable in every input.
    """
    a = 0.0 if extinction is None else jnp.asarray(extinction)
    flux_true = 10.0 ** (-0.4 * (jnp.asarray(mag) + a - 22.5))
    sigma = _band_flux_error(depth, snr, size, psf_fwhm)
    flux = flux_true + sigma * jnp.asarray(z_flux, dtype=flux_true.dtype)
    if dereddening is not None:
        factor = 10.0 ** (0.4 * jnp.asarray(dereddening))
        flux, sigma = flux * factor, sigma * factor
    return flux, jnp.broadcast_to(sigma, flux.shape)


def observe_photometry(
    c: Mapping[str, ArrayLike],
    cond: Mapping[str, ArrayLike],
    latents: Mapping[str, ArrayLike] | Float[ArrayLike, " n ..."],
) -> dict[str, Array]:
    """The default observation model of `selection_function`: Gaussian sky-limited photometry.

    An `Observer` has signature ``observe(c, cond, latents) -> c_hat``, mapping
    a population's true properties, one position's conditions, and explicit
    noise latents to what the survey measures for each object. This one calls
    `observe_fluxes` with 5-sigma depths.

    Parameters
    ----------
    c
        `"mag"`: intrinsic magnitudes `(N, B)`; optional `"size"`: half-light
        radii `(N,)` in arcsec.
    cond
        One position's conditions: `"depth"` `(B,)` 5-sigma point-source
        limiting magnitudes; optional `"extinction"` and `"dereddening"`
        `(B,)` in magnitudes, and `"psf_fwhm"` `(B,)` in arcsec.
    latents
        Unit-normal noise array of shape `(N, B)`, or a mapping containing
        `"flux"` of that shape.

    Returns
    -------
    `{"flux", "flux_err"}` `(N, B)` in nanomaggies, and `"resolution"` `(N,)`
    (first band's PSF) when sizes and PSF are given.
    """
    z_flux = latents["flux"] if isinstance(latents, Mapping) else latents
    size, psf = c.get("size"), cond.get("psf_fwhm")
    flux, flux_err = observe_fluxes(
        c["mag"],
        z_flux,
        depth=cond["depth"],
        extinction=cond.get("extinction"),
        dereddening=cond.get("dereddening"),
        size=size,
        psf_fwhm=psf,
    )
    out = {"flux": flux, "flux_err": flux_err}
    if size is not None and psf is not None:
        out["resolution"] = resolution(size, jnp.asarray(psf)[0])
    return out


def selection_function(
    cut: Cut,
    c: Mapping[str, ArrayLike],
    z: Float[ArrayLike, " n"],
    latents: Any,
    *,
    z_edges: Float[ArrayLike, " m"],
    conditions: Mapping[str, ArrayLike],
    observe: Observer = observe_photometry,
    weights: Float[ArrayLike, " n"] | None = None,
    batch_size: int = 16,
) -> tuple[Float[Array, " p"], Float[Array, " p k"]]:
    """Expected selected fraction and redshift distribution under each set of conditions.

    For every pixel `p` (any set of condition vectors), the probability that
    population member `i` passes `cut` is averaged over the leading draw axis
    of `latents`, `P_ip = < cut(observe(c, conditions_p, latents_d)) >`. The
    same latents are reused for every pixel, so the result is a smooth function
    of the conditions with no pixel-to-pixel Monte Carlo noise. Then

    - `fraction[p] = sum_i w_i P_ip / sum_i w_i`, the selected fraction of
      the population, which is the visibility of the sample;
    - `nz[p, j] = sum_{i in bin j} w_i P_ip / (sum_i w_i * dz_j)`, its
      redshift distribution, normalised so `sum_j nz[p, j] dz_j = fraction[p]`.

    The observation model is an argument: `observe_photometry` (Gaussian
    noise) by default, or any `Observer` with signature
    `observe(c, cond, latents)`, such as a transfer emulator.

    Parameters
    ----------
    cut
        `cut(measured) -> weight in [0, 1]` of shape `(N,)`, called with the
        dictionary `observe` returns. A smooth cut (sigmoids rather than steps)
        makes the result differentiable; an `Observer` that returns detection
        probabilities can be used with a cut that multiplies by them.
    c
        Population properties, each an array with leading dimension `N`
        (for the default observer: `"mag"` `(N, B)` and optional `"size"`).
    z
        Population redshifts, shape `(N,)`.
    latents
        Pytree of latent arrays with leading draw dimension `D` (averaged over
        via `jax.vmap`), or an empty dict `{}` for deterministic observers.
    z_edges
        Redshift bin edges, shape `(Z + 1,)`.
    conditions
        Conditions per pixel, each an array with leading dimension `P`
        (for the default observer: `"depth"` `(P, B)` and optional
        `"extinction"`, `"dereddening"`, `"psf_fwhm"` `(P, B)`).
    observe
        `observe(c, conditions_p, latents_d) -> measured`, with `conditions_p`
        one pixel's conditions.
    weights
        Optional population weights, shape `(N,)`.
    batch_size
        Pixels evaluated together; memory scales as `batch_size * D`
        times the size of one observation of the population.

    Returns
    -------
    fraction
        `(P,)` selected fraction.
    nz
        `(P, Z)` selected redshift distribution.

    Differentiable in the conditions, the population and any parameters
    closed over by `cut` and `observe`, when both are smooth.
    """
    z = jnp.asarray(z)
    dtype = z.dtype
    n_obj = z.shape[0]
    w = jnp.ones(n_obj, dtype=dtype) if weights is None else jnp.asarray(weights, dtype=dtype)
    w = w / jnp.sum(w)
    z_edges = jnp.asarray(z_edges, dtype=dtype)
    nbin = z_edges.shape[0] - 1
    zbin = jnp.clip(jnp.searchsorted(z_edges, z, side="right") - 1, 0, nbin - 1)
    inside = (z >= z_edges[0]) & (z < z_edges[-1])
    hist = jax.nn.one_hot(zbin, nbin, dtype=dtype) * (w * inside)[:, None] / jnp.diff(z_edges)
    has_draws = len(jax.tree_util.tree_leaves(latents)) > 0

    def one_pixel(cond):
        if has_draws:
            prob = jnp.mean(jax.vmap(lambda lat: cut(observe(c, cond, lat)))(latents), axis=0)
        else:
            prob = cut(observe(c, cond, latents))
        return jnp.dot(prob, w), prob @ hist

    return jax.lax.map(one_pixel, conditions, batch_size=batch_size)


def _extract_population_arrays(
    model: Any,
    population: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
) -> tuple[dict[str, Array], Array, Array, Array, Array, Array, Array, Array, Array, Any]:
    """Unpack population inputs, weights, bin probabilities, redshift indices, and shapes."""
    from . import transfer

    z = jnp.asarray(population["z"])
    dtype = z.dtype if jnp.issubdtype(z.dtype, jnp.floating) else jnp.float32
    z = z.astype(dtype)
    n = z.shape[0]

    bin_prob = (
        jnp.asarray(population["bin_prob"], dtype=dtype)
        if "bin_prob" in population
        else jnp.ones((n, 1), dtype=dtype)
    )
    if bin_prob.ndim == 1:
        bin_prob = bin_prob[:, None]

    pop_w = (
        jnp.asarray(population["pop_weight"], dtype=dtype)
        if "pop_weight" in population
        else jnp.ones(n, dtype=dtype)
    )

    z_edges = jnp.asarray(cond["z_edges"], dtype=dtype)
    n_z = z_edges.shape[0] - 1
    z_idx = jnp.clip(jnp.searchsorted(z_edges, z, side="right") - 1, 0, n_z - 1)
    z_in = ((z >= z_edges[0]) & (z < z_edges[-1])).astype(dtype)

    if "features" in cond:
        inp_all = {k: jnp.asarray(v, dtype=dtype) for k, v in cond["features"](population, cond).items()}
    else:
        req_names = dict.fromkeys(
            name
            for layer in (model.detection, model.measurement, model.shapes, model.response, model.coupling)
            if layer is not None
            for name in layer.input_names
            if name not in transfer._measured_inputs(layer, model.measurement)
        )
        inp_all = {
            name: (
                jnp.asarray(population[name], dtype=dtype)
                if name in population
                else jnp.broadcast_to(jnp.asarray(cond[name], dtype=dtype), (n,))
            )
            for name in req_names
        }

    if "e_abs" in inp_all:
        e_abs = inp_all["e_abs"]
    elif "e_abs" in population:
        e_abs = jnp.asarray(population["e_abs"], dtype=dtype)
    elif "e_int" in population:
        e_abs = jnp.sqrt(jnp.sum(jnp.asarray(population["e_int"], dtype=dtype) ** 2, axis=-1) + 1e-24)
    else:
        e_abs = jnp.zeros(n, dtype=dtype)

    if "e_psf" in population:
        e_psf_sq = jnp.sum(jnp.asarray(population["e_psf"], dtype=dtype) ** 2, axis=-1)
    elif "e_psf" in cond:
        ep = jnp.asarray(cond["e_psf"], dtype=dtype)
        e_psf_sq = jnp.broadcast_to(jnp.sum(ep**2, axis=-1), (n,))
    else:
        e_psf_sq = jnp.zeros(n, dtype=dtype)

    return inp_all, pop_w, bin_prob, z_edges, z_idx, z_in, e_abs, e_psf_sq, z, dtype


def _quadrature_outputs(model: Any, outputs: Sequence[str]) -> tuple[str, ...]:
    """Measured quantities to integrate over: the selection's own, then any other the shape layers take as inputs."""
    from . import transfer

    names = tuple(dict.fromkeys((
        *outputs,
        *transfer._measured_inputs(model.shapes, model.measurement),
        *transfer._measured_inputs(model.response, model.measurement),
        *transfer._measured_inputs(model.coupling, model.measurement),
    )))
    if len(names) > 3:
        raise ValueError(f"selected_sample integrates over at most 3 measured quantities; "
                         f"the selection and the shape layers together use {names}")
    return names


def _layer_state_for_chunk(
    model: Any,
    chunk_inputs: Mapping[str, Array],
    c_e_abs: Array,
    c_e_psf_sq: Array,
    outputs: tuple[str, ...],
    lensing_fn: Callable[..., dict[str, Array]] | None,
    dtype: Any,
):
    """Detection and MDN moments and their (kappa, shear) JVP tangents.

    With a shear-coupling layer the shear tangent is zero, because that layer carries the
    whole effect of shear. Detection usually includes cuts on the measured quantities, and
    the objects shear brings across such a cut arrive at its edge: the shift of the
    measured quantities puts them there, while a change of the detection probability would
    spread them over every measured value.
    """
    from . import transfer

    chunk_size = c_e_abs.shape[0]
    lens = transfer._lensing_inputs if lensing_fn is None else lensing_fn

    def _state(kap: Array, shu: Array):
        inp_l = lens(chunk_inputs, kap, shu, c_e_abs)
        p_det = transfer.detection_probability(model.detection, inp_l).astype(dtype)
        if model.measurement is not None and len(outputs) > 0:
            w_m, mu_m, chol_m = transfer._sub_gaussian(model.measurement, inp_l, outputs)
            return p_det, w_m.astype(dtype), mu_m.astype(dtype), chol_m.astype(dtype), inp_l
        return p_det, jnp.zeros((chunk_size, 1), dtype=dtype), jnp.zeros((chunk_size, 1, 1), dtype=dtype), jnp.ones((chunk_size, 1, 1, 1), dtype=dtype), inp_l

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    state0, d_kap = jax.jvp(lambda k: _state(k, zero), (zero,), (one,))
    if model.coupling is not None:
        return state0, d_kap, jax.tree_util.tree_map(jnp.zeros_like, d_kap), c_e_abs, c_e_psf_sq

    # A shear along the intrinsic ellipticity moves the mean measured shape by A |e_int|, so the
    # tangent of the lensed inputs enters the mean shear with 0.5 * A * |e_int|.
    _, d_shr = jax.jvp(lambda s: _state(zero, s), (zero,), (one,))
    a_obj = 1.0 if model.shapes is None else transfer._mean_shape_slope(model.measurement, model.shapes, chunk_inputs)
    scale_geom = 0.5 * a_obj * c_e_abs
    d_shr = jax.tree_util.tree_map(lambda t: t * scale_geom.reshape((-1,) + (1,) * (t.ndim - 1)), d_shr)
    return state0, d_kap, d_shr, c_e_abs, c_e_psf_sq


def prepare_sample_cache(
    model: Any,
    population: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
) -> dict[str, Any]:
    """Precompute `TransferModel` outputs and lensing tangents for repeated `selected_sample` calls.

    When passed as ``cond["cache"]``, `selected_sample` skips re-evaluating the
    neural networks across optimisation steps while producing identical values
    and gradients with respect to ``phi``.
    """
    inp_all, pop_w, bin_prob, z_edges, z_idx, z_in, e_abs, e_psf_sq, _, dtype = _extract_population_arrays(
        model, population, cond
    )
    outputs = _quadrature_outputs(model, cond.get("outputs", ()))
    lensing_fn = cond.get("lensing_fn")
    n = pop_w.shape[0]
    chunk_size = min(int(cond.get("chunk_size", 4096)), n)
    n_chunks = -(-n // chunk_size)
    pad = n_chunks * chunk_size - n

    def _chunk_arr(a: Array) -> Array:
        if pad:
            a = jnp.concatenate([a, jnp.repeat(a[-1:], pad, axis=0)], axis=0)
        return a.reshape(n_chunks, chunk_size, *a.shape[1:])

    mask_valid = jnp.ones(n, dtype=dtype)
    if pad:
        mask_valid = jnp.concatenate([mask_valid, jnp.zeros(pad, dtype=dtype)], axis=0)
    mask_chunks = mask_valid.reshape(n_chunks, chunk_size)

    def _eval(c_inp, c_ea, c_ep):
        return _layer_state_for_chunk(model, c_inp, c_ea, c_ep, outputs, lensing_fn, dtype)

    if n_chunks == 1:
        layer_chunks = _eval(inp_all, e_abs, e_psf_sq)
        layer_chunks = jax.tree_util.tree_map(lambda x: x[None], layer_chunks)
    else:
        layer_chunks = jax.lax.map(
            lambda c: _eval(*c),
            ({k: _chunk_arr(v) for k, v in inp_all.items()}, _chunk_arr(e_abs), _chunk_arr(e_psf_sq)),
        )

    return {
        "outputs": outputs,
        "dtype": dtype,
        "n_chunks": n_chunks,
        "chunk_size": chunk_size,
        "n_bins": bin_prob.shape[1],
        "pop_w_tot": jnp.sum(pop_w),
        "z_edges": z_edges,
        "layer_chunks": layer_chunks,
        "pop_w_chunks": _chunk_arr(pop_w),
        "bin_prob_chunks": _chunk_arr(bin_prob),
        "z_idx_chunks": _chunk_arr(z_idx),
        "z_in_chunks": _chunk_arr(z_in),
        "mask_chunks": mask_chunks,
    }


def selected_sample(
    phi: Any,
    model: Any,
    population: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
) -> dict[str, Any]:
    """Smooth per-bin sample statistics of a selection ``phi`` through a `TransferModel`.

    Evaluates exact expected selection weights over ``model.measurement`` (via
    `transfer.measurement_box_prob` or `transfer.measurement_expectation`) and
    computes per tomographic bin the sums below. The shape variance
    ``v = E[|e|^2 | x, y] / 2`` and the shear response ``R`` are evaluated at the
    measured quantities ``y`` when the shape layers take them, inside the same
    integral as the weight, so a weight that also selects on shape is charged for it.

    - ``n_eff``: effective source number density ``(n_bins,)`` in ``arcmin^-2``
      (scaled by ``cond.get("density_scale", 1.0)``);
    - ``sigma_e``: per-component RMS raw measured ellipticity ``(n_bins,)``;
    - ``nz``: normalised redshift distributions ``(n_bins, n_z)`` on ``z_mid``,
      weighted by ``pop_weight * bin_prob * E[W] * R_gamma``;
    - ``z_mid``: redshift bin centres ``(n_z,)``;
    - ``R_gamma``, ``R_sel``, ``R_total``: mean per-object shear response,
      selection response, and their sum, each ``(n_bins,)``. With a shear-coupling layer
      shear moves each measured quantity in proportion to ``e . gamma``, which carries
      probability and shape variance across cuts and weight gradients; without one it
      changes detection and the measured quantities through the lensed true properties;
    - ``magnification_slope``, ``alpha_mag``, ``s_mag``: ``d ln N / d kappa``,
      ``0.5 * d ln N / d kappa``, and ``0.2 * d ln N / d kappa``, each ``(n_bins,)``;
    - ``fraction``: expected selected fraction of the parent population ``(n_bins,)``;
    - ``moments``: dict of weighted expected summaries per bin ``(n_bins,)`` when
      ``cond["summary_fn"]`` is supplied.

    Every output is smooth and differentiable with respect to ``phi``; a gradient
    evaluates each of the ``cond["chunk_size"]`` blocks of objects again, so its
    memory is set by the block and not by the size of the population.
    Pass ``cond["cache"] = prepare_sample_cache(model, population, cond)`` to
    reuse precomputed layer evaluations and lensing tangents across steps.
    """
    from . import transfer

    cuts_fn = cond.get("cuts_fn")
    weight_fn = cond.get("weight_fn")
    summary_fn = cond.get("summary_fn")
    lensing_fn = cond.get("lensing_fn")
    outputs_cfg = cond.get("outputs")
    n_quad = int(cond.get("n_quad", 6 if (weight_fn is None and summary_fn is None) else 4))
    cache = cond.get("cache")

    if cache is not None:
        dtype = cache["dtype"]
        n_bins = cache["n_bins"]
        pop_w_tot = cache["pop_w_tot"]
        z_edges = cache["z_edges"]
        n_z = z_edges.shape[0] - 1
        dz = jnp.diff(z_edges)
        z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
        outputs = cache["outputs"]
        n_chunks = cache["n_chunks"]
    else:
        inp_all, pop_w, bin_prob, z_edges, z_idx, z_in, e_abs, e_psf_sq, _, dtype = _extract_population_arrays(
            model, population, cond
        )
        n = pop_w.shape[0]
        n_bins = bin_prob.shape[1]
        pop_w_tot = jnp.sum(pop_w)
        n_z = z_edges.shape[0] - 1
        dz = jnp.diff(z_edges)
        z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
        if outputs_cfg is not None:
            outputs = tuple(outputs_cfg)
        elif cuts_fn is None and weight_fn is None and isinstance(phi, Mapping):
            outputs = tuple(phi)
        elif model.measurement is not None and cuts_fn is not None:
            sample_b = cuts_fn(phi, {k: v[:1] for k, v in inp_all.items()})
            outputs = tuple(sample_b) if sample_b else ()
        else:
            outputs = ()
        outputs = _quadrature_outputs(model, outputs)
        chunk_size = min(int(cond.get("chunk_size", 4096)), n)
        n_chunks = -(-n // chunk_size)
        pad = n_chunks * chunk_size - n

        def _chunk_arr(a: Array) -> Array:
            if pad:
                a = jnp.concatenate([a, jnp.repeat(a[-1:], pad, axis=0)], axis=0)
            return a.reshape(n_chunks, chunk_size, *a.shape[1:])

        mask_valid = jnp.ones(n, dtype=dtype)
        if pad:
            mask_valid = jnp.concatenate([mask_valid, jnp.zeros(pad, dtype=dtype)], axis=0)
        mask_chunks = mask_valid.reshape(n_chunks, chunk_size)

    shapes_see_y = bool(
        transfer._measured_inputs(model.shapes, model.measurement)
        or transfer._measured_inputs(model.response, model.measurement)
        or transfer._measured_inputs(model.coupling, model.measurement)
        or (model.coupling is not None and any(limit is not None for limit in model.coupling.limits))
    )
    box_only = weight_fn is None and summary_fn is None and not shapes_see_y

    def _eval_from_layer(layer_state, c_pop_w, c_bin_prob, c_z_idx, c_z_in, c_valid):
        state0, d_kap, d_shr, c_e_abs, c_e_psf_sq = layer_state
        p_det0, w_m0, mu_m0, chol_m0, inp0 = state0
        inp_y = {k: v[:, None, None] for k, v in inp0.items()}
        one = jnp.ones((p_det0.shape[0], 1, 1), dtype=dtype)

        def _shape_terms(y: dict[str, Array]) -> tuple[Array, Array]:
            """Shape variance per component and shear response at (x, y), broadcastable to ``(N, C, M)``."""
            var_e, r = 0.5 * c_e_abs[:, None, None] ** 2, one
            if model.shapes is not None:
                cols = {**inp_y, **transfer._measured_columns(model.shapes, model.measurement, y)}
                a, alpha, log_sig = jnp.moveaxis(transfer._evaluate(model.shapes, cols).astype(dtype), -1, 0)
                var_e = a**2 * var_e + 0.5 * alpha**2 * c_e_psf_sq[:, None, None] + transfer._noise_variance(log_sig)
            if model.response is not None:
                cols = {**inp_y, **transfer._measured_columns(model.response, model.measurement, y)}
                r = transfer._evaluate(model.response, cols)[..., 0].astype(dtype)
            return var_e, r

        def _shift(y: dict[str, Array]) -> dict[str, Array]:
            """Shift ``dy_k`` of each integrated quantity per unit shear along the measured ellipticity."""
            cols = {**inp_y, **transfer._measured_columns(model.coupling, model.measurement, y)}
            layer = model.coupling
            kappa = transfer._shift_per_shear(layer, cols).astype(dtype)
            return {k: kappa[..., i] if limit is None else kappa[..., i] * transfer._shift_slope(
                        transfer._in_fitted_range(model.measurement, k, y[k]), limit)
                    for i, (k, limit) in enumerate(zip(layer.output_names, layer.limits)) if k in outputs}

        def _bounds(inp_l):
            return cuts_fn(phi, inp_l) if cuts_fn is not None else (phi if weight_fn is None else None)

        def _weight(y: dict[str, Array], inp_l) -> Array:
            return one if weight_fn is None else weight_fn(y, phi, inp_l).astype(dtype)

        def _shear_flow(y: dict[str, Array]) -> Array:
            """``v sum_k dy_k dw/dy_k``: change of the weight, times shape variance, per unit shear."""
            var_e, shift = _shape_terms(y)[0], _shift(y)
            slope = {k: jax.jvp(lambda t: jnp.broadcast_to(_weight({**y, k: t}, inp0), t.shape), (y[k],), (jnp.ones_like(y[k]),))[1]
                     for k in shift}
            return var_e * sum(shift[k] * slope[k] for k in shift)

        def _shear_flux(bounds) -> Array:
            """Shape variance that a unit shear carries into the selection box through its faces."""
            total = jnp.zeros_like(p_det0)
            for k, (lower, upper) in (bounds or {}).items():
                if k not in model.coupling.output_names:
                    continue
                for at, sign in ((lower, 1.0), (upper, -1.0)):
                    if at is not None:
                        total = total + sign * transfer._flux_from_gaussian(
                            w_m0, mu_m0, chol_m0, lambda y: _weight(y, inp0) * _shape_terms(y)[0] * _shift(y)[k],
                            outputs, k, at, bounds, n_quad=n_quad)
            return total

        def _expected_weight(st):
            p_d, wm, mum, chm, inp_l = st
            bounds = _bounds(inp_l)
            if weight_fn is not None:
                return p_d * transfer._expectation_from_gaussian(
                    wm, mum, chm, lambda y: _weight(y, inp_l), outputs, bounds=bounds, n_quad=n_quad
                ).astype(dtype)
            if model.measurement is None or not bounds:
                return p_d
            box = {name: bounds.get(name, (None, None)) for name in outputs}
            return p_d * transfer._box_prob_from_gaussian(wm, mum, chm, outputs, box, n_quad=n_quad).astype(dtype)

        e_mom: dict[str, Array] = {}
        if model.measurement is None or box_only:
            var_e, r = (t[:, 0, 0] for t in _shape_terms({}))
            e_w1 = e_w2 = _expected_weight(state0)
            e_w2v, e_wr, e_wvr = e_w1 * var_e, e_w1 * r, e_w1 * var_e * r
        else:
            def _fused(y: dict[str, Array]):
                w = _weight(y, inp0)
                var_e, r = _shape_terms(y)
                moms = summary_fn(y, inp0) if summary_fn is not None else {}
                flow = _shear_flow(y) if model.coupling is not None and weight_fn is not None else jnp.zeros_like(w)
                sums = (w, w * w, w * w * var_e, w * r, w * var_e * r, flow)
                return sums, {k: w * v.astype(dtype) for k, v in moms.items()}

            sums, e_mom = jax.tree_util.tree_map(
                lambda v: p_det0 * v.astype(dtype),
                transfer._expectation_from_gaussian(
                    w_m0, mu_m0, chol_m0, _fused, outputs, bounds=_bounds(inp0), n_quad=n_quad
                ),
            )
            e_w1, e_w2, e_w2v, e_wr, e_wvr, e_flow = sums
            if model.coupling is not None:
                e_flow = e_flow + p_det0 * _shear_flux(_bounds(inp0))

        _, dw_dkappa = jax.jvp(_expected_weight, (state0,), (d_kap,))
        _, dw_dshear = jax.jvp(_expected_weight, (state0,), (d_shr,))
        if model.coupling is not None:
            if box_only and model.measurement is not None:
                kappa = _shift({})
                d_mu = jnp.stack([kappa[k][..., 0] if k in kappa else jnp.zeros_like(p_det0)[:, None] for k in outputs], -1)
                at_mu = lambda mu: _expected_weight((p_det0, w_m0, mu, chol_m0, inp0))  # noqa: E731
                e_flow = var_e * jax.jvp(at_mu, (mu_m0,), (jnp.broadcast_to(d_mu, mu_m0.shape),))[1]
            dw_dshear = dw_dshear + e_flow
        if model.detection.ellipticity_slope is not None:
            beta = model.detection.ellipticity_slope[0].astype(dtype)
            dw_dshear = dw_dshear + 2.0 * beta * (1.0 - p_det0) * e_wvr

        wb = (c_pop_w * c_valid)[:, None] * c_bin_prob
        s1 = jnp.einsum("nb,n->b", wb, e_w1)
        s2 = jnp.einsum("nb,n->b", wb, e_w2)
        ve = jnp.einsum("nb,n->b", wb, e_w2v)
        sr = jnp.einsum("nb,n->b", wb, e_wr)
        ssel = jnp.einsum("nb,n->b", wb, dw_dshear)
        skap = jnp.einsum("nb,n->b", wb, dw_dkappa)

        w_nz = wb * (e_wr * c_z_in)[:, None]
        nz_chunk = jnp.zeros((n_bins, n_z), dtype=dtype).at[:, c_z_idx].add(w_nz.T)
        mom_sums = {k: jnp.einsum("nb,n->b", wb, v) for k, v in e_mom.items()}
        return s1, s2, ve, sr, ssel, skap, nz_chunk, mom_sums

    if cache is not None:
        chunks = (
            cache["layer_chunks"],
            cache["pop_w_chunks"],
            cache["bin_prob_chunks"],
            cache["z_idx_chunks"],
            cache["z_in_chunks"],
            cache["mask_chunks"],
        )
        if n_chunks == 1:
            one = jax.tree_util.tree_map(lambda x: x[0], chunks)
            s1, s2, ve, sr, ssel, skap, nz_raw, mom_sums = _eval_from_layer(*one)
        else:
            outs = jax.lax.map(jax.checkpoint(lambda c: _eval_from_layer(*c)), chunks)
            s1, s2, ve, sr, ssel, skap, nz_raw = (jnp.sum(x, axis=0) for x in outs[:7])
            mom_sums = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), outs[7])
    else:
        def _chunk_eval(c_inp, c_e_abs, c_e_psf_sq, *c_rest):
            ls = _layer_state_for_chunk(model, c_inp, c_e_abs, c_e_psf_sq, outputs, lensing_fn, dtype)
            return _eval_from_layer(ls, *c_rest)

        if n_chunks == 1:
            s1, s2, ve, sr, ssel, skap, nz_raw, mom_sums = _chunk_eval(
                inp_all, e_abs, e_psf_sq, pop_w, bin_prob, z_idx, z_in, mask_chunks[0]
            )
        else:
            chunks = (
                {k: _chunk_arr(v) for k, v in inp_all.items()},
                _chunk_arr(e_abs),
                _chunk_arr(e_psf_sq),
                _chunk_arr(pop_w),
                _chunk_arr(bin_prob),
                _chunk_arr(z_idx),
                _chunk_arr(z_in),
                mask_chunks,
            )
            outs = jax.lax.map(jax.checkpoint(lambda c: _chunk_eval(*c)), chunks)
            s1, s2, ve, sr, ssel, skap, nz_raw = (jnp.sum(x, axis=0) for x in outs[:7])
            mom_sums = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), outs[7])

    density_scale = jnp.asarray(cond.get("density_scale", 1.0), dtype=dtype)
    eps = jnp.asarray(1e-30, dtype=dtype)
    s1_safe = jnp.maximum(s1, eps)
    s2_safe = jnp.maximum(s2, eps)

    frac = s1 / jnp.maximum(pop_w_tot, eps)
    n_eff = density_scale * (s1**2) / (jnp.maximum(pop_w_tot, eps) * s2_safe)
    sigma_e = jnp.sqrt(jnp.maximum(ve / s2_safe, eps))
    r_gamma = sr / s1_safe
    r_sel = ssel / s1_safe
    r_total = r_gamma + r_sel
    dlnn_dkappa = skap / s1_safe

    nz_norm = jnp.sum(nz_raw * dz[None, :], axis=-1, keepdims=True)
    nz = nz_raw / jnp.maximum(nz_norm, eps)

    result: dict[str, Any] = {
        "n_eff": n_eff,
        "sigma_e": sigma_e,
        "nz": nz,
        "z_mid": z_mid,
        "R_gamma": r_gamma,
        "R_sel": r_sel,
        "R_total": r_total,
        "magnification_slope": dlnn_dkappa,
        "alpha_mag": 0.5 * dlnn_dkappa,
        "s_mag": 0.2 * dlnn_dkappa,
        "fraction": frac,
    }
    if mom_sums:
        result["moments"] = {k: v / s1_safe for k, v in mom_sums.items()}
    return result


# ---------------------------------------------------------------------------
# Spatially varying redshift distributions and expected spectra
# ---------------------------------------------------------------------------


def _shell_bin_matrix(z_edges: np.ndarray, shells: Sequence[RadialWindow], n_sub: int = 16) -> np.ndarray:
    """`K[s, j]`: mean of shell window `W_s(z)` over redshift bin `j`."""
    z_edges = np.asarray(z_edges, dtype=np.float64)
    t = (np.arange(n_sub) + 0.5) / n_sub
    zs = z_edges[:-1, None] + np.diff(z_edges)[:, None] * t[None, :]
    return np.stack(
        [np.interp(zs, np.asarray(sh.za), np.asarray(sh.wa), left=0.0, right=0.0).mean(axis=1) for sh in shells]
    )


def shell_visibility(
    nz: ArrayLike,
    nz_parent: ArrayLike,
    z_edges: ArrayLike,
    shells: Sequence[RadialWindow],
) -> Array:
    """Per-shell visibility of a sample whose redshift distribution varies across the sky.

    The selected fraction of the parent population that lies in shell `s`
    at pixel `p` is `V[s, p] = int W_s(z) n(z|p) dz / int W_s(z) n_parent(z) dz`.
    Passing `V` as `visibility` to `clustering.sample_galaxies` together with
    the parent `n(z)` and parent density thins each shell by its own
    selection, so the sampled catalogue has the spatially varying `n(z|p)`.

    Parameters
    ----------
    nz
        Selected redshift distribution per pixel, shape `(npix, Z)`
        (`selection_function`), in units of the parent population.
    nz_parent
        Parent redshift distribution on the same bins, shape `(Z,)`.
    z_edges
        Bin edges, shape `(Z + 1,)`.
    shells
        `S` radial windows.

    Returns
    -------
    `(S, npix)` visibility, zero for shells the parent does not populate.
    Differentiable in `nz`.
    """
    k = jnp.asarray(_shell_bin_matrix(np.asarray(z_edges), shells))
    num = jnp.asarray(nz) @ k.T
    den = k @ jnp.asarray(nz_parent)
    return jnp.where(den[None, :] > 0, num / jnp.where(den > 0, den, 1.0)[None, :], 0.0).T


def overdensity_weights(
    visibility: ArrayLike,
    mask: ArrayLike,
    *,
    shell_fractions: ArrayLike | None = None,
    bias: ArrayLike | None = None,
    additive: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Linear map from matter shells to the observed galaxy overdensity.

    The expected count in pixel `p` is proportional to
    `sum_s f_s V_s(p) (1 + b_s delta_s(p)) + A(p)`, where `A` is an
    unclustered contaminant (stars) in units of the mean galaxy density.
    Dividing by its mean over the footprint `M` gives the observed
    overdensity

    `delta_obs(p) = sum_s w_s(p) delta_s(p) + c(p)`,

    with `w_s = mask f_s b_s V_s / Vbar` and
    `c = mask ((sum_s f_s V_s + A) / Vbar - 1)`, `Vbar` the masked mean of
    `sum_s f_s V_s + A`. The weights `w_s` carry the multiplicative coupling
    of the selection to the clustering; `c` is the deterministic imprint.

    Parameters
    ----------
    visibility
        Per-shell visibility `V_s`, shape `(S, npix)`; a single tracer with
        selection `S(p)` is `S[None]`.
    mask
        Footprint mask in `[0, 1]`, shape `(npix,)`.
    shell_fractions
        Fraction `f_s` of the parent population in each shell, shape `(S,)`
        (default `1/S`).
    bias
        Linear galaxy bias `b_s`, shape `(S,)` (default 1).
    additive
        Optional unclustered contaminant density `A(p)` relative to the mean
        galaxy density, shape `(npix,)`.

    Returns
    -------
    weights, offset
        `(S, npix)` and `(npix,)`. Differentiable.
    """
    v = jnp.asarray(visibility)
    m = jnp.asarray(mask, dtype=v.dtype)
    n_shell = v.shape[0]
    f = jnp.full(n_shell, 1.0 / n_shell, dtype=v.dtype) if shell_fractions is None else jnp.asarray(shell_fractions)
    b = jnp.ones(n_shell, dtype=v.dtype) if bias is None else jnp.asarray(bias)
    total = jnp.tensordot(f, v, axes=(0, 0))
    if additive is not None:
        total = total + jnp.asarray(additive)
    vbar = jnp.sum(m * total) / jnp.sum(m)
    weights = m * (f * b)[:, None] * v / vbar
    offset = m * (total / vbar - 1.0)
    return weights, offset


@lru_cache(maxsize=16)
def _wigner_d(n_gl: int, lmax: int, m1: int, m2: int) -> tuple[np.ndarray, np.ndarray]:
    """Wigner `d^l_{m1 m2}(theta)` on `n_gl` Gauss-Legendre nodes, `(n_gl, lmax + 1)`, and the node weights.

    Three-term recurrence in `l` from `l0 = max(|m1|, |m2|)`; zero below `l0`.
    """
    x, wts = np.polynomial.legendre.leggauss(n_gl)
    d = np.zeros((n_gl, lmax + 1))
    l0 = max(abs(m1), abs(m2))
    if (m1, m2) == (0, 0):
        d[:, 0] = 1.0
        d[:, 1] = x
        start = 1
    else:
        d[:, l0] = {
            (2, 2): ((1 + x) / 2) ** 2,
            (2, -2): ((1 - x) / 2) ** 2,
            (2, 0): math.sqrt(3.0 / 8.0) * (1 - x**2),
        }[(m1, m2)]
        start = l0
    for ell in range(start, lmax):
        a = ell * math.sqrt(((ell + 1) ** 2 - m1**2) * ((ell + 1) ** 2 - m2**2))
        b = (ell + 1) * math.sqrt(max((ell**2 - m1**2) * (ell**2 - m2**2), 0))
        d[:, ell + 1] = ((2 * ell + 1) * (ell * (ell + 1) * x - m1 * m2) * d[:, ell] - b * d[:, ell - 1]) / a
    return d, wts


def _to_corr(cls: jax.Array, d: np.ndarray) -> jax.Array:
    """`xi(x) = sum_l (2l+1)/(4 pi) C_l d^l(x)` for spectra `(..., L + 1)` on the nodes of `d`."""
    ell = np.arange(cls.shape[-1])
    return jnp.asarray(cls) @ jnp.asarray(((2 * ell + 1) / (4 * math.pi)) * d[:, : cls.shape[-1]]).T


def _to_cl(xi: jax.Array, d: np.ndarray, wts: np.ndarray, lmax: int) -> jax.Array:
    """`C_l = 2 pi int xi(x) d^l(x) dx` by Gauss-Legendre quadrature, `l <= lmax`."""
    return 2 * math.pi * (xi * jnp.asarray(wts)) @ jnp.asarray(d[:, : lmax + 1])


# @sc [decision:observe_and_transfer.variable_depth_mode_coupling]
def expected_cls(
    cls: ArrayLike,
    weights_a: ArrayLike,
    weights_b: ArrayLike | None = None,
    *,
    lmax: int,
    spins: tuple[int, int] = (0, 0),
    offset_a: ArrayLike | None = None,
    offset_b: ArrayLike | None = None,
    window_lmax: int | None = None,
    nthreads: int = 1,
) -> Array:
    """Exact expected pseudo-spectrum of fields modulated by a selection.

    For observed fields `a(n) = sum_s w^a_s(n) f_s(n) + c_a(n)` (and likewise
    `b`) with statistically isotropic shell fields `f_s` of cross-spectra
    `C^{ss'}_l`, the expected full-sky pseudo-spectrum (the `C_l` of the
    weighted, unnormalised maps, what `healpy.anafast` returns) is

    `<C~^{ab}_l> = sum_{s s'} sum_l' M_{l l'}[w^a_s, w^b_s'] C^{ss'}_l' + C~^{c_a c_b}_l`,

    the mode-coupling of each spectrum by the cross-spectrum of its two
    weight maps, plus the spectrum of the deterministic offsets. The coupling
    is evaluated as a product of correlation functions on Gauss-Legendre
    nodes, `xi~(theta) = sum_{ss'} xi^{ss'}(theta) xi^{w_s w_s'}(theta)`:
    because a real weight multiplies a field of any spin without rotating it,
    the pair average of the weighted field factorises into the weights'
    correlation function times the field's, for densities (`d^l_{00}`),
    shear (`xi_+` with `d^l_{22}`, `xi_-` with `d^l_{2,-2}`) and their cross
    (`d^l_{20}`). This equals the Wigner-3j mode-coupling matrices, E-to-B
    leakage included, and costs `O(lmax^2)` per spectrum instead of
    `O(lmax^3)`. It holds for any isotropic fields, Gaussian or not.

    Parameters
    ----------
    cls
        Shell cross-spectra `C^{ss'}_l` of shape `(S, S, L + 1)`: density
        spectra for `spins=(0, 0)`, E-mode shear spectra for `(2, 2)`
        (B modes zero), density-E cross-spectra for `(0, 2)`. Power above `L`
        is treated as zero.
    weights_a, weights_b
        Weight maps `(S, npix)` (`overdensity_weights`, or source-count times
        lensing weights for a convergence or shear field); `weights_b`
        defaults to `weights_a`.
    lmax
        Output maximum multipole.
    spins
        Spins of fields `a` and `b`: `(0, 0)`, `(2, 2)` or `(0, 2)`.
    offset_a, offset_b
        Optional deterministic maps `(npix,)` of spin-0 fields; `offset_b`
        defaults to `offset_a` when `weights_b` is not given.
    window_lmax
        Band limit of the weight-map spectra (default
        `min(3 nside - 1, lmax + L)`).
    nthreads
        Threads for the transforms.

    Returns
    -------
    `(lmax + 1,)` expected pseudo-spectrum for `(0, 0)` and `(0, 2)` (the
    density-E cross; density-B is zero), `(2, lmax + 1)` pseudo EE and BB for
    `(2, 2)`. Differentiable in `cls`, the weight maps and the offsets.
    """
    cls = jnp.asarray(cls)
    wa = jnp.asarray(weights_a)
    same = weights_b is None
    wb = wa if same else jnp.asarray(weights_b)
    if same and offset_b is None:
        offset_b = offset_a
    n_shell = wa.shape[0]
    l_in = cls.shape[-1] - 1
    nside = sht.npix2nside(wa.shape[-1])
    lw = min(3 * nside - 1, lmax + l_in) if window_lmax is None else int(window_lmax)

    alm_a = jnp.stack([sht.map2alm(wa[s], lw, nthreads=nthreads) for s in range(n_shell)])
    alm_b = alm_a if same else jnp.stack([sht.map2alm(wb[s], lw, nthreads=nthreads) for s in range(n_shell)])
    win = jnp.stack([sht.alm2cl(alm_a[s][None, :], alm_b, lmax=lw) for s in range(n_shell)])  # (S, S, lw + 1)
    n_gl = (lmax + l_in + lw) // 2 + 2
    c_flat, w_flat = cls.reshape(-1, l_in + 1), win.reshape(-1, lw + 1)

    if spins == (0, 0):
        pad_c = jnp.zeros((n_shell**2, n_gl), dtype=cls.dtype).at[:, : l_in + 1].set(c_flat)
        pad_w = jnp.zeros((n_shell**2, n_gl), dtype=win.dtype).at[:, : lw + 1].set(w_flat)
        to_corr = jax.vmap(lambda c: lognormal.cl2corr(c, nthreads=nthreads))
        xi = jnp.sum(to_corr(pad_c) * to_corr(pad_w), axis=0)
        out = lognormal.corr2cl(xi, nthreads=nthreads)[: lmax + 1]
        if offset_a is not None:
            oa = sht.map2alm(jnp.asarray(offset_a), lmax, nthreads=nthreads)
            ob = oa if offset_b is offset_a else sht.map2alm(jnp.asarray(offset_b), lmax, nthreads=nthreads)
            out = out + sht.alm2cl(oa, ob, lmax=lmax)
        return out

    lmax_d = max(l_in, lw, lmax)
    d00, wts = _wigner_d(n_gl, lmax_d, 0, 0)
    xi_w = _to_corr(w_flat, d00)
    if spins == (0, 2):
        d20, _ = _wigner_d(n_gl, lmax_d, 2, 0)
        return _to_cl(jnp.sum(_to_corr(c_flat, d20) * xi_w, axis=0), d20, wts, lmax)
    if spins == (2, 2):
        dp, _ = _wigner_d(n_gl, lmax_d, 2, 2)
        dm, _ = _wigner_d(n_gl, lmax_d, 2, -2)
        plus = _to_cl(jnp.sum(_to_corr(c_flat, dp) * xi_w, axis=0), dp, wts, lmax)
        minus = _to_cl(jnp.sum(_to_corr(c_flat, dm) * xi_w, axis=0), dm, wts, lmax)
        return jnp.stack([(plus + minus) / 2, (plus - minus) / 2])
    raise ValueError(f"spins must be (0, 0), (0, 2) or (2, 2); got {spins!r}")


# ---------------------------------------------------------------------------
# Catalogues and randoms
# ---------------------------------------------------------------------------


def apply_selection(
    key: jax.Array,
    ra: np.ndarray,
    dec: np.ndarray,
    visibility: np.ndarray,
) -> np.ndarray:
    """Thin an existing catalogue by a selection map.

    Each object is kept with probability `V(p) / max(V)` of its pixel, so an
    unselected mock (from an N-body lightcone, or any catalogue) becomes one
    with the selection's spatial modulation, up to a constant density factor.

    Parameters
    ----------
    key
        JAX PRNG key.
    ra, dec
        Positions in degrees, shape `(N,)`.
    visibility
        Selection map `(npix,)`, non-negative.

    Returns
    -------
    `(N,)` boolean keep-mask. Not differentiable.
    """
    vis = np.asarray(visibility, dtype=np.float64)
    prob = np.asarray(pixel_values(vis / vis.max(), ra, dec))
    u = np.asarray(jax.random.uniform(key, prob.shape, dtype=jnp.float64))
    return u < prob


def sample_randoms(
    ngal: float,
    key: jax.Array,
    *,
    visibility: np.ndarray,
    nz: np.ndarray | None = None,
    z_edges: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Unclustered randoms that follow the selection in position and redshift.

    Positions are Poisson-sampled with density `ngal * V(p)`; with `nz`
    (`selection_function`) each random draws its redshift from the selected
    distribution `n(z|p)` of its own pixel, so the randoms carry the variable
    depth as well as the angular selection.

    Parameters
    ----------
    ngal
        Random density in arcmin^-2 where `V = 1`.
    key
        JAX PRNG key.
    visibility
        Selection map `(npix,)`.
    nz
        Optional per-pixel redshift distribution `(npix, Z)`.
    z_edges
        Bin edges `(Z + 1,)`, required with `nz`.

    Returns
    -------
    ra, dec, z
        Degrees, and redshifts (`None` without `nz`). Not differentiable.
    """
    k_pos, k_z = jax.random.split(key)
    ra, dec, _ = clustering.sample_uniform_randoms(ngal, k_pos, visibility=visibility)
    if nz is None:
        return ra, dec, None
    nz = np.asarray(nz, dtype=np.float64)
    z_edges = np.asarray(z_edges, dtype=np.float64)
    n_bin = nz.shape[1]
    # Per-pixel CDFs stacked as one increasing sequence `pixel + F_p(z)`, so a single
    # search places every random in its own pixel's distribution (memory O(npix Z + N)).
    pdf = nz * np.diff(z_edges)
    cdf = np.cumsum(pdf, axis=1)
    cdf = cdf / np.where(cdf[:, -1:] > 0, cdf[:, -1:], 1.0)
    stacked = (np.arange(nz.shape[0])[:, None] + cdf).ravel()
    ipix = _pixel_index(sht.npix2nside(nz.shape[0]), ra, dec)
    u = np.asarray(jax.random.uniform(k_z, (ra.shape[0],), dtype=jnp.float64))
    flat = np.minimum(np.searchsorted(stacked, ipix + u, side="left"), stacked.size - 1)
    j = np.clip(flat - ipix * n_bin, 0, n_bin - 1)
    below = np.where(j > 0, cdf[ipix, np.maximum(j - 1, 0)], 0.0)
    width = cdf[ipix, j] - below
    t = np.clip((u - below) / np.where(width > 0, width, 1.0), 0.0, 1.0)
    return ra, dec, z_edges[j] + t * np.diff(z_edges)[j]


def organised_visibility(
    counts: np.ndarray,
    templates: np.ndarray,
    mask: np.ndarray,
    *,
    n_groups: int,
    key: jax.Array,
    som_shape: tuple[int, int] = (20, 20),
) -> np.ndarray:
    """Data-driven visibility from groups of pixels with similar conditions.

    The organised-random construction of KiDS (Johnston et al. 2021), on
    pixels: a self-organising map is trained on the template values of the
    footprint pixels, its cells are clustered hierarchically into `n_groups`
    groups of similar conditions, and each pixel gets the mean galaxy density
    of its group divided by the footprint mean. Randoms drawn from this map
    (`sample_randoms`) absorb the density variation the templates explain,
    without a parametric model.

    Parameters
    ----------
    counts
        Galaxy counts per pixel, shape `(npix,)`.
    templates
        Template maps, shape `(K, npix)`.
    mask
        Footprint mask in `[0, 1]` (fractional area), shape `(npix,)`.
    n_groups
        Number of pixel groups.
    key
        JAX PRNG key for the map initialisation.
    som_shape
        Shape of the self-organising map.

    Returns
    -------
    `(npix,)` visibility with masked mean 1 (times `mask`). Not differentiable.
    """
    from ..redshift import calibration

    mask = np.asarray(mask, dtype=np.float64)
    pix = np.flatnonzero(mask > 0)
    features = np.asarray(templates, dtype=np.float64)[:, pix].T
    som = calibration.train_som(features, som_shape, key=key)
    cells, _ = calibration.assign_som(som, features)
    groups = calibration.group_som_cells(som, n_groups)[np.asarray(cells)]
    cnt = np.bincount(groups, weights=np.asarray(counts, dtype=np.float64)[pix], minlength=n_groups)
    area = np.bincount(groups, weights=mask[pix], minlength=n_groups)
    density = cnt / np.where(area > 0, area, 1.0)
    vis = np.zeros_like(mask)
    vis[pix] = density[groups] * mask[pix]
    return vis / (np.sum(vis) / np.sum(mask))
