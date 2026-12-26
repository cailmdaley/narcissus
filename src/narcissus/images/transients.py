"""Transients: a supernova whose spectrum changes from night to night, drawn in repeated exposures of one field.

A `Visit` holds the conditions of one exposure: seeing, air mass, noise, zero point, astrometry. `draw_visit`
draws the stars, galaxies, and transients of a field as that exposure records them, each with a point-spread
function (PSF) averaged over its own spectrum, so a supernova's PSF changes as it cools. `salt_spectrum` gives
the spectrum of a type Ia supernova, and `place_in_host` a position that follows the light of its galaxy.
The light is noiseless: `record` adds the sensor's effects and the noise, from normal deviates that you draw,
so two simulations can share their noise.

Nothing else in `narcissus` calls this module. It isn't differentiable. Magnitudes are AB, pixels are 0-based,
and spectra are energy per unit wavelength in the observer's frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.special import gammaincinv

from narcissus.images.psf.chromatic import load_bandpass, sed_photon_weights

__all__ = [
    "Visit",
    "blackbody",
    "band_magnitude",
    "brighter_fatter",
    "draw_visit",
    "nonlinearity",
    "place_in_host",
    "point_source",
    "record",
    "refraction_arcsec",
    "salt_spectrum",
]

_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(3)


@dataclass(frozen=True)
class Visit:
    """Conditions of one exposure.

    Attributes
    ----------
    shape : tuple of int
        Rows and columns.
    jacobian : (2, 2) array
        Arcsec east and north per pixel in x and y, at the middle of the field.
    fwhm : float
        FWHM of the atmospheric PSF at ``lam_ref_nm`` [arcsec], pixel response excluded.
    zero_point : float
        AB magnitude of a source of 1 ADU.
    noise : float
        Scatter of a blank pixel [ADU].
    gain : float
        Electrons per ADU, for the photon noise of the objects.
    mjd : float
        Date.
    beta, g1, g2 : float
        Slope of the Moffat profile, and the shear of the PSF along (+east, +north).
    gradient : (3, 2) array
        Change of (ln FWHM, g1, g2) per 1000 pixels in x and y, from the middle of the chip.
    lam_ref_nm : float
        Wavelength at which the astrometry holds and `fwhm` is defined.
    seeing_alpha : float
        Exponent of the FWHM with wavelength.
    zenith_deg, parallactic_deg : float
        Zenith angle, and the angle from north through east to the zenith.
    pressure_kpa, temp_k, h2o_pressure_kpa : float
        Air at the telescope.
    saturation : float
        Level at which `record` clips [ADU].
    """

    shape: tuple[int, int]
    jacobian: np.ndarray
    fwhm: float
    zero_point: float
    noise: float
    gain: float
    mjd: float = 0.0
    beta: float = 3.0
    g1: float = 0.0
    g2: float = 0.0
    gradient: np.ndarray = field(default_factory=lambda: np.zeros((3, 2)))
    lam_ref_nm: float = 600.0
    seeing_alpha: float = -0.2
    zenith_deg: float = 0.0
    parallactic_deg: float = 0.0
    pressure_kpa: float = 78.0
    temp_k: float = 283.15
    h2o_pressure_kpa: float = 0.8
    saturation: float = np.inf


# Spectra --------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _salt_model(source: str) -> Any:
    import sncosmo

    return sncosmo.Model(source=source)


def salt_spectrum(
    phase_days: float, wave_nm: np.ndarray, *, z: float, x0: float, x1: float = 0.0, c: float = 0.0, source: str = "salt3"
) -> np.ndarray:
    """Flux density [erg/s/cm^2/A] of a type Ia supernova, ``phase_days`` after peak in the observer's frame.

    ``source`` names a SALT model known to ``sncosmo``, which downloads it on first use. The flux is zero outside
    the model's phases and wavelengths, and where the model goes negative.
    """
    model = _salt_model(source)
    model.set(z=z, t0=0.0, x0=x0, x1=x1, c=c)
    wave = np.asarray(wave_nm, dtype=np.float64) * 10.0
    inside = (wave >= model.minwave()) & (wave <= model.maxwave())
    flux = np.zeros(wave.shape)
    if inside.any() and model.mintime() <= phase_days <= model.maxtime():
        flux[inside] = np.maximum(model.flux(phase_days, wave[inside]), 0.0)
    return flux


def blackbody(wave_nm: np.ndarray, temp_k: float) -> np.ndarray:
    """Black-body spectrum per unit wavelength, equal to 1 at 550 nm."""
    planck = lambda lam: lam**-5.0 / np.expm1(1.438777e7 / (lam * temp_k))
    return planck(np.asarray(wave_nm, dtype=np.float64)) / planck(550.0)


def band_magnitude(wave_nm: np.ndarray, sed_flam: np.ndarray, bandpass: str | tuple[np.ndarray, np.ndarray]) -> float:
    """AB magnitude of a spectrum in erg/s/cm^2/A, counting photons."""
    lam, trans = load_bandpass(bandpass)
    grid = np.unique(np.concatenate([lam, np.asarray(wave_nm)[(wave_nm > lam[0]) & (wave_nm < lam[-1])]]))
    t = np.interp(grid, lam, trans)
    counts = np.trapezoid(np.interp(grid, wave_nm, sed_flam, 0.0, 0.0) * t * grid, grid)
    reference = np.trapezoid(3.630780547701e-20 * 2.99792458e18 / (grid * 10.0) ** 2 * t * grid, grid)
    return float(-2.5 * np.log10(counts / reference)) if counts > 0.0 else np.inf


# Positions ------------------------------------------------------------------------------------------------------------


def place_in_host(
    u: np.ndarray, *, hlr: float, sersic_n: float, axis_ratio: float = 1.0, angle_rad: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Offsets (east, north) [arcsec] that follow the light of a Sérsic galaxy, from uniform deviates ``u`` of shape (N, 2).

    ``hlr`` is the half-light radius of the ellipse's geometric mean, and ``angle_rad`` its major axis from east to north.
    """
    u = np.asarray(u, dtype=np.float64)
    b = gammaincinv(2.0 * sersic_n, 0.5)
    r = hlr * (gammaincinv(2.0 * sersic_n, u[..., 0]) / b) ** sersic_n
    major = r * np.cos(2.0 * np.pi * u[..., 1]) / np.sqrt(axis_ratio)
    minor = r * np.sin(2.0 * np.pi * u[..., 1]) * np.sqrt(axis_ratio)
    cos, sin = np.cos(angle_rad), np.sin(angle_rad)
    return major * cos - minor * sin, major * sin + minor * cos


# Drawing --------------------------------------------------------------------------------------------------------------


def refraction_arcsec(lam_nm: np.ndarray, visit: Visit) -> np.ndarray:
    """Shift toward the zenith [arcsec] of light at ``lam_nm`` relative to ``visit.lam_ref_nm``."""
    from narcissus.images.psf.chromatic import _dcr_shift_arcsec

    return _dcr_shift_arcsec(
        lam_nm, visit.lam_ref_nm, visit.zenith_deg,
        pressure=visit.pressure_kpa, temperature=visit.temp_k, H2O_pressure=visit.h2o_pressure_kpa,
    )


def _shape_at(visit: Visit, x: float, y: float) -> tuple[float, float, float]:
    """FWHM [arcsec] at the reference wavelength and shear of the PSF at a pixel."""
    ny, nx = visit.shape
    d = np.asarray(visit.gradient) @ np.array([(x - nx / 2) / 1000.0, (y - ny / 2) / 1000.0])
    return visit.fwhm * np.exp(d[0]), visit.g1 + d[1], visit.g2 + d[2]


def point_source(
    visit: Visit, x: float, y: float, lam_nm: np.ndarray, photon_weights: np.ndarray, half: int
) -> tuple[slice, slice, np.ndarray]:
    """Unit-flux image of a point source, cut to the exposure: ``(rows, columns, light)``.

    ``x, y`` is where the astrometry puts it. Light at each wavelength is a sheared Moffat profile, moved by
    refraction and integrated over every pixel by Gauss-Legendre quadrature with 3 x 3 points.
    """
    ny, nx = visit.shape
    ix, iy = int(np.rint(x)), int(np.rint(y))
    x0, x1, y0, y1 = max(ix - half, 0), min(ix + half + 1, nx), max(iy - half, 0), min(iy + half + 1, ny)
    if x0 >= x1 or y0 >= y1:
        return slice(0, 0), slice(0, 0), np.zeros((0, 0))
    fwhm, g1, g2 = _shape_at(visit, x, y)
    px = (np.arange(x0, x1)[:, None] + 0.5 * _GAUSS_X).ravel() - x
    py = (np.arange(y0, y1)[:, None] + 0.5 * _GAUSS_X).ravel() - y
    jac = np.asarray(visit.jacobian)
    east = jac[0, 0] * px[None, :] + jac[0, 1] * py[:, None]
    north = jac[1, 0] * px[None, :] + jac[1, 1] * py[:, None]
    shift = refraction_arcsec(np.asarray(lam_nm), visit)
    q = np.radians(visit.parallactic_deg)
    unit = 2.0 ** (1.0 / visit.beta) - 1.0
    light = np.zeros(east.shape)
    for lam, w, s in zip(lam_nm, photon_weights, shift):
        if w == 0.0:
            continue
        e, n = east - s * np.sin(q), north - s * np.cos(q)
        # Undo an area-preserving shear, as galsim.Shear(g1, g2) applies it.
        a, b = (1.0 - g1) * e - g2 * n, (1.0 + g1) * n - g2 * e
        k = 4.0 * unit / (fwhm * (lam / visit.lam_ref_nm) ** visit.seeing_alpha) ** 2
        light += w * k * (visit.beta - 1.0) / np.pi * (1.0 + k * (a * a + b * b) / (1.0 - g1**2 - g2**2)) ** -visit.beta
    light = light.reshape(y1 - y0, 3, x1 - x0, 3)
    light = np.einsum("ijkl,j,l->ik", light, _GAUSS_W / 2.0, _GAUSS_W / 2.0) * abs(np.linalg.det(jac))
    return slice(y0, y1), slice(x0, x1), light


def _stamp_half(visit: Visit, flux: float, extra: float, limit: float) -> int:
    """Half-size of the stamp beyond which a source of ``flux`` ADU stays below ``limit`` times the pixel noise."""
    scale = np.sqrt(abs(np.linalg.det(visit.jacobian)))
    alpha = visit.fwhm / scale / (2.0 * np.sqrt(2.0 ** (1.0 / visit.beta) - 1.0))
    peak = flux * (visit.beta - 1.0) / (np.pi * alpha**2)
    r = alpha * np.sqrt(max((peak / (limit * visit.noise)) ** (1.0 / visit.beta) - 1.0, 0.0))
    return int(np.clip(np.ceil(r + extra / scale), 12, 150))


def draw_visit(
    visit: Visit,
    bandpass: str | tuple[np.ndarray, np.ndarray],
    seds: Sequence[tuple[np.ndarray, np.ndarray]],
    points: Mapping[str, np.ndarray] | None = None,
    galaxies: Mapping[str, np.ndarray] | None = None,
    *,
    n_lam: int = 5,
    limit: float = 0.02,
) -> np.ndarray:
    """Noiseless light of the objects of a field in one exposure [ADU].

    Parameters
    ----------
    visit : Visit
        Conditions of the exposure.
    bandpass : str or tuple of (np.ndarray, np.ndarray)
        As in :func:`~narcissus.images.psf.chromatic.load_bandpass`: a name, or wavelengths [nm] and throughput.
    seds : sequence of tuple of (np.ndarray, np.ndarray)
        Wavelengths [nm] and flux density of each spectrum, in any unit: only the shape is used.
    points, galaxies : mapping, optional
        Columns ``x``, ``y`` [pixels], ``mag`` [AB], and ``sed`` (index in ``seds``). Galaxies add ``hlr``
        [arcsec], ``n`` (Sérsic index), and ``g1``, ``g2`` (shear along east and north). An infinite magnitude
        draws nothing.
    n_lam : int, optional
        Number of wavelengths for each spectrum.
    limit : float, optional
        Light below this fraction of the pixel noise is cut, except beyond 150 pixels, where all light is.
    """
    image = np.zeros(visit.shape)
    nodes = [sed_photon_weights(w, f, bandpass, n_lam=n_lam) for w, f in seds]
    if points is not None:
        for x, y, mag, s in zip(points["x"], points["y"], points["mag"], points["sed"]):
            if not np.isfinite(mag):
                continue
            flux = 10.0 ** (0.4 * (visit.zero_point - mag))
            rows, cols, light = point_source(visit, x, y, *nodes[int(s)], _stamp_half(visit, flux, 0.0, limit))
            image[rows, cols] += flux * light
    if galaxies is not None:
        _add_galaxies(image, visit, nodes, galaxies, limit)
    return image


def _add_galaxies(image: np.ndarray, visit: Visit, nodes: list, galaxies: Mapping[str, np.ndarray], limit: float) -> None:
    import galsim

    params = galsim.GSParams(folding_threshold=2e-3, maxk_threshold=5e-4, maximum_fft_size=16384)
    (a, b), (c, d) = np.asarray(visit.jacobian)
    wcs = galsim.JacobianWCS(a, b, c, d)
    angle = np.radians(visit.parallactic_deg)
    shifts = [refraction_arcsec(lam, visit) for lam, _ in nodes]
    ny, nx = visit.shape
    columns = ("x", "y", "mag", "sed", "hlr", "n", "g1", "g2")
    for x, y, mag, s, hlr, n, g1, g2 in zip(*(galaxies[k] for k in columns)):
        if not np.isfinite(mag):
            continue
        flux = 10.0 ** (0.4 * (visit.zero_point - mag))
        half = _stamp_half(visit, flux, 3.0 * hlr, limit)
        ix, iy = int(np.rint(x)), int(np.rint(y))
        if ix + half < 0 or iy + half < 0 or ix - half >= nx or iy - half >= ny:
            continue
        fwhm, p1, p2 = _shape_at(visit, x, y)
        lam, weights = nodes[int(s)]
        psf = galsim.Add([
            galsim.Moffat(beta=visit.beta, fwhm=fwhm * (l / visit.lam_ref_nm) ** visit.seeing_alpha, flux=w, gsparams=params)
            .shear(g1=p1, g2=p2)
            .shift(t * np.sin(angle), t * np.cos(angle))
            for l, w, t in zip(lam, weights, shifts[int(s)]) if w > 0.0
        ])
        profile = galsim.Sersic(n=n, half_light_radius=hlr, flux=flux, gsparams=params).shear(g1=g1, g2=g2)
        side = 2 * half + 1
        stamp = galsim.Convolve([profile, psf], gsparams=params).drawImage(nx=side, ny=side, wcs=wcs, offset=(x - ix, y - iy)).array
        x0, x1, y0, y1 = max(ix - half, 0), min(ix + half + 1, nx), max(iy - half, 0), min(iy + half + 1, ny)
        image[y0:y1, x0:x1] += stamp[y0 - iy + half : y1 - iy + half, x0 - ix + half : x1 - ix + half]


# Sensor and noise -----------------------------------------------------------------------------------------------------


def nonlinearity(light: np.ndarray, fraction: float, level: float) -> np.ndarray:
    """Signal of a sensor that reads high by ``fraction`` at ``level`` ADU, in proportion to the signal."""
    return light * (1.0 + fraction * light / level)


def brighter_fatter(light: np.ndarray, strength: float) -> np.ndarray:
    """Move charge from bright pixels to their neighbors: each pair of adjacent pixels exchanges ``strength`` times the
    product of their mean and their difference [1/ADU]. The total charge is conserved."""
    out = light.copy()
    for axis in (0, 1):
        a = np.moveaxis(light, axis, 0)
        flow = 0.5 * strength * (a[1:] + a[:-1]) * (a[1:] - a[:-1])
        o = np.moveaxis(out, axis, 0)
        o[:-1] += flow
        o[1:] -= flow
    return out


def record(light: np.ndarray, visit: Visit, normal: np.ndarray, *, sky: float = 0.0) -> np.ndarray:
    """Add noise to an exposure, from one unit normal deviate per pixel, and clip it at saturation.

    The variance is the blank pixel's plus the photon noise of ``light``. ``sky`` [ADU] is added to the level only.
    """
    variance = visit.noise**2 + np.maximum(light, 0.0) / visit.gain
    return np.minimum(light + sky + normal * np.sqrt(variance), visit.saturation)
