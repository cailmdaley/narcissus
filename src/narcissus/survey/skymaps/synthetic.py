"""A synthetic imaging survey: camera, dithered pointings and weather.

Generates the per-CCD exposure table a real survey would have produced, so
every sky-level and pixel-level tool can run without survey data, and so a
mock survey's depth pattern (CCD gaps, dither overlaps, seeing and
transparency varying from exposure to exposure) can be made realistic.

- `camera_grid`: a focal plane tiled by a rectangular grid of CCDs.
- `project_camera`: a camera's CCD corners and WCS at given boresights,
  shared with the real-survey loaders.
- `dither_pointings`: fields covering an RA/Dec rectangle, repeated in
  offset passes.
- `Weather`: the statistics of seeing, sky brightness and transparency.
- `observe`: schedule the pointings into nights, draw the weather, and return
  an `ExposureTable` (with a TAN WCS header per CCD) and the CCD corners.

The observing model is deliberately simple. Seeing is log-normal, correlated
from one exposure to the next within a night (an AR(1) process), and grows
with airmass as `X^0.6`. Atmospheric extinction is `k X`; a fraction of nights
is cloudy, with an exponentially distributed extra loss per exposure. The sky
is a dark-sky surface brightness brightened by a per-night exponential term
(moon and twilight). Noise is sky shot noise plus read noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import numpy as np

from ...contracts.conditions import ExposureTable
from .geometry import _rng_from_key, tangent_plane_to_sky

__all__ = [
    "Camera",
    "camera_grid",
    "project_camera",
    "dither_pointings",
    "Weather",
    "SyntheticSurvey",
    "observe",
]


@dataclass(frozen=True)
class Camera:
    """A focal plane of CCDs, fixed relative to the boresight.

    Attributes
    ----------
    corners
        Tangent-plane offsets `(xi, eta)` from the boresight, degrees, of each
        CCD's corners at pixel coordinates `(0.5, 0.5)`, `(naxis1 + 0.5, 0.5)`,
        `(naxis1 + 0.5, naxis2 + 0.5)`, `(0.5, naxis2 + 0.5)`; shape `(C, 4, 2)`.
        `xi` points to increasing RA and `eta` to the north.
    naxis1, naxis2
        CCD size in pixels.
    pixel_scale
        Arcsec per pixel.
    """

    corners: np.ndarray
    naxis1: int
    naxis2: int
    pixel_scale: float

    @property
    def size(self) -> tuple[float, float]:
        """Extent of the focal plane along `xi` and `eta`, degrees."""
        return float(np.ptp(self.corners[..., 0])), float(np.ptp(self.corners[..., 1]))


def camera_grid(
    n_x: int,
    n_y: int,
    *,
    naxis1: int,
    naxis2: int,
    pixel_scale: float,
    gap: float | tuple[float, float],
) -> Camera:
    """A focal plane of `n_x` by `n_y` CCDs centred on the boresight.

    Parameters
    ----------
    n_x, n_y
        Number of CCDs along `xi` and `eta`.
    naxis1, naxis2
        CCD size in pixels along `xi` and `eta`.
    pixel_scale
        Arcsec per pixel.
    gap
        Gap between adjacent CCDs in arcsec, one value or `(along xi, along eta)`.
        For example CFHT MegaCam is `camera_grid(9, 4, naxis1=2048, naxis2=4612,
        pixel_scale=0.187, gap=(13, 80))` (approximately: its outer rows have
        wider gaps).

    Returns
    -------
    Camera
    """
    gx, gy = (gap, gap) if np.isscalar(gap) else gap
    w = naxis1 * pixel_scale / 3600.0
    h = naxis2 * pixel_scale / 3600.0
    step_x = w + gx / 3600.0
    step_y = h + gy / 3600.0
    ix, iy = np.meshgrid(np.arange(n_x), np.arange(n_y), indexing="xy")
    x0 = (ix.ravel() - 0.5 * (n_x - 1)) * step_x - 0.5 * w
    y0 = (iy.ravel() - 0.5 * (n_y - 1)) * step_y - 0.5 * h
    box = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    corners = np.stack([x0, y0], axis=1)[:, None, :] + box[None, :, :]
    return Camera(corners, int(naxis1), int(naxis2), float(pixel_scale))


def project_camera(
    camera: Camera,
    ra: np.ndarray,
    dec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Place a camera at boresights `(ra, dec)`: sky corners and a TAN WCS header for every CCD.

    Each CCD's WCS is the affine map through its corners (its own pixel
    scale, rotation and shear, no higher-order distortion), tangent at the
    boresight.

    Parameters
    ----------
    camera
        Focal-plane layout.
    ra, dec
        Boresight positions in degrees, shape `(E,)`.

    Returns
    -------
    ra, dec
        CCD corners in degrees, shape `(E * C, 4)`, exposure-major.
    headers
        FITS header text per CCD, length `E * C`.
    """
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    n_exp, n_ccd = ra.size, camera.corners.shape[0]
    xi = np.broadcast_to(camera.corners[None, :, :, 0], (n_exp, n_ccd, 4))
    eta = np.broadcast_to(camera.corners[None, :, :, 1], (n_exp, n_ccd, 4))
    c_ra, c_dec = tangent_plane_to_sky(xi, eta, ra[:, None, None], dec[:, None, None])
    # Affine pixel -> tangent-plane map of each CCD: columns are d(xi, eta)/d(x, y).
    c = camera.corners
    cd = np.stack([(c[:, 1] - c[:, 0]) / camera.naxis1, (c[:, 3] - c[:, 0]) / camera.naxis2], axis=-1)
    crpix = 0.5 - np.einsum("cij,cj->ci", np.linalg.inv(cd), c[:, 0])
    headers = [
        _tan_header(ra[e], dec[e], crpix[k], cd[k], camera.naxis1, camera.naxis2)
        for e in range(n_exp)
        for k in range(n_ccd)
    ]
    return c_ra.reshape(-1, 4), c_dec.reshape(-1, 4), headers


def dither_pointings(
    ra_range: tuple[float, float],
    dec_range: tuple[float, float],
    *,
    field: tuple[float, float],
    n_pass: int,
    offset: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boresight positions tiling an RA/Dec rectangle in `n_pass` offset passes.

    Fields sit on rows of constant declination spaced by `field[1]`, and along
    each row are spaced by `field[0] / cos(dec)`. Pass `k` shifts the whole
    pattern by `k * offset` (degrees on the sky, along RA and Dec), so the
    CCD gaps of one pass fall on the CCDs of the others.

    Parameters
    ----------
    ra_range, dec_range
        Rectangle in degrees; `ra_range[0] > ra_range[1]` wraps through RA = 0.
    field
        Field spacing `(along RA, along Dec)` in degrees, normally the focal-plane size.
    n_pass
        Number of passes.
    offset
        Shift between passes in degrees; `field / n_pass` along both axes when omitted.

    Returns
    -------
    ra, dec, pass_index
        Shape `(F,)` each, ordered by pass, then row, then RA.
    """
    fx, fy = field
    ox, oy = (fx / n_pass, fy / n_pass) if offset is None else offset
    ra_lo, ra_hi = ra_range
    ra_span = (ra_hi - ra_lo) % 360.0 or 360.0
    out_ra, out_dec, out_pass = [], [], []
    for k in range(n_pass):
        decs = np.arange(dec_range[0] + 0.5 * fy + k * oy, dec_range[1], fy)
        for d in decs:
            step = fx / np.cos(np.radians(d))
            ras = np.arange(0.5 * step + k * ox / np.cos(np.radians(d)), ra_span, step)
            out_ra.append((ra_lo + ras) % 360.0)
            out_dec.append(np.full(ras.size, d))
            out_pass.append(np.full(ras.size, k))
    return np.concatenate(out_ra), np.concatenate(out_dec), np.concatenate(out_pass)


@dataclass(frozen=True)
class Weather:
    """Statistics of the observing conditions.

    Attributes
    ----------
    seeing
        Median zenith seeing FWHM, arcsec.
    seeing_scatter
        Standard deviation of log seeing.
    seeing_correlation
        Correlation of log seeing between consecutive exposures of a night.
    sky
        Dark-sky surface brightness, AB mag arcsec^-2.
    sky_brightening
        Mean of the exponential per-night brightening of the sky, mag.
    extinction
        Atmospheric extinction per unit airmass, mag.
    cloudy_fraction
        Fraction of nights with cloud.
    cloud_loss
        Mean of the exponential extra extinction per exposure on cloudy nights, mag.
    """

    seeing: float = 0.7
    seeing_scatter: float = 0.25
    seeing_correlation: float = 0.9
    sky: float = 20.8
    sky_brightening: float = 0.3
    extinction: float = 0.1
    cloudy_fraction: float = 0.2
    cloud_loss: float = 0.2


class SyntheticSurvey(NamedTuple):
    """Exposure table of a synthetic survey and the sky corners of its CCDs (degrees, `(N, 4)`)."""

    exposures: ExposureTable
    ra: np.ndarray
    dec: np.ndarray


def observe(
    ra: np.ndarray,
    dec: np.ndarray,
    camera: Camera,
    *,
    key: jax.Array,
    band: str,
    exptime: float,
    zeropoint: float,
    weather: Weather = Weather(),
    gain: float = 1.6,
    read_noise: float = 5.0,
    latitude: float = 19.83,
    hour_angle: float = 2.0,
    exposures_per_night: int = 300,
    mjd_start: float = 60000.0,
    overhead: float = 30.0,
) -> SyntheticSurvey:
    """Observe a list of pointings with a camera under random weather.

    Exposures are taken in the order given, `exposures_per_night` to a night.
    Each is observed at a uniformly drawn hour angle within `+-hour_angle`,
    which sets its airmass at the site's `latitude`.

    Parameters
    ----------
    ra, dec
        Boresight positions in degrees, shape `(E,)`, e.g. from `dither_pointings`.
    camera
        Focal-plane layout.
    key
        JAX PRNG key for the weather and hour angles.
    band
        Band name written to every row.
    exptime
        Exposure time, s.
    zeropoint
        AB magnitude giving 1 electron per second above the atmosphere.
    weather
        Observing-condition statistics.
    gain
        Electrons per ADU.
    read_noise
        Read noise, electrons.
    latitude
        Site latitude in degrees (default Maunakea).
    hour_angle
        Largest hour angle, hours.
    exposures_per_night
        Exposures per night.
    mjd_start
        MJD of the first exposure.
    overhead
        Time between exposures beyond the exposure time, s.

    Returns
    -------
    SyntheticSurvey
        One row per CCD and exposure (`E * C` rows, exposure-major) with
        `psf_fwhm` filled, and the CCD corners.
    """
    rng = _rng_from_key(key)
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    n_exp = ra.size
    night = np.arange(n_exp) // exposures_per_night
    first = np.r_[True, night[1:] != night[:-1]]

    ha = np.radians(15.0 * rng.uniform(-hour_angle, hour_angle, n_exp))
    lat, d = np.radians(latitude), np.radians(dec)
    airmass = 1.0 / (np.sin(lat) * np.sin(d) + np.cos(lat) * np.cos(d) * np.cos(ha))

    rho = weather.seeing_correlation
    shock = rng.standard_normal(n_exp)
    log_seeing = np.empty(n_exp)
    for i in range(n_exp):
        log_seeing[i] = shock[i] if first[i] else rho * log_seeing[i - 1] + np.sqrt(1 - rho**2) * shock[i]
    fwhm = weather.seeing * np.exp(weather.seeing_scatter * log_seeing) * airmass**0.6

    n_night = night[-1] + 1
    cloudy = rng.uniform(size=n_night) < weather.cloudy_fraction
    cloud = np.where(cloudy[night], rng.exponential(weather.cloud_loss, n_exp), 0.0)
    sky_sb = weather.sky - rng.exponential(weather.sky_brightening, n_night)[night]

    zp_adu = zeropoint + 2.5 * np.log10(exptime / gain) - weather.extinction * airmass - cloud
    pix_area = camera.pixel_scale**2
    sky_adu = 10.0 ** (-0.4 * (sky_sb - zp_adu)) * pix_area
    noise_var = sky_adu / gain + (read_noise / gain) ** 2
    mjd = mjd_start + night + (np.arange(n_exp) % exposures_per_night) * (exptime + overhead) / 86400.0

    c_ra, c_dec, headers = project_camera(camera, ra, dec)
    n_ccd = camera.corners.shape[0]
    per_ccd = lambda v: np.repeat(np.asarray(v), n_ccd)  # noqa: E731
    n_rows = n_exp * n_ccd
    ra_min, ra_max = _ra_bounds(c_ra)
    columns = {
        "exp_id": per_ccd(np.arange(n_exp)),
        "ccd_id": np.tile(np.arange(n_ccd), n_exp),
        "band": [band] * n_rows,
        "ra_min": ra_min,
        "ra_max": ra_max,
        "dec_min": c_dec.min(axis=1),
        "dec_max": c_dec.max(axis=1),
        "wcs_header": headers,
        "naxis1": np.full(n_rows, camera.naxis1),
        "naxis2": np.full(n_rows, camera.naxis2),
        "pixel_scale": np.full(n_rows, camera.pixel_scale),
        "trim_offset_x": np.zeros(n_rows),
        "trim_offset_y": np.zeros(n_rows),
        "zeropoint": per_ccd(zp_adu),
        "exptime": np.full(n_rows, exptime),
        "sky_bg": per_ccd(sky_adu),
        "noise_var": per_ccd(noise_var),
        "gain": np.full(n_rows, gain),
        "blank_sky_var_ratio": np.ones(n_rows),
        "saturation_adu": np.full(n_rows, 65535.0),
        "airmass": per_ccd(airmass),
        "mjd": per_ccd(mjd),
        "mask_flags": np.zeros(n_rows, dtype=np.int32),
        "image_path": [""] * n_rows,
        "weight_path": [""] * n_rows,
        "mask_path": [""] * n_rows,
        "psf_fwhm": per_ccd(fwhm),
    }
    return SyntheticSurvey(ExposureTable.from_columns(columns), c_ra, c_dec)


def _tan_header(
    ra0: float, dec0: float, crpix: np.ndarray, cd: np.ndarray, naxis1: int, naxis2: int
) -> str:
    """FITS header text of a TAN WCS tangent at `(ra0, dec0)` with CD matrix `cd` (degrees per pixel)."""
    cards = {
        "NAXIS": 2,
        "NAXIS1": naxis1,
        "NAXIS2": naxis2,
        "CTYPE1": "'RA---TAN'",
        "CTYPE2": "'DEC--TAN'",
        "CRVAL1": f"{ra0:.12f}",
        "CRVAL2": f"{dec0:.12f}",
        "CRPIX1": f"{crpix[0]:.6f}",
        "CRPIX2": f"{crpix[1]:.6f}",
        "CD1_1": f"{cd[0, 0]:.12e}",
        "CD1_2": f"{cd[0, 1]:.12e}",
        "CD2_1": f"{cd[1, 0]:.12e}",
        "CD2_2": f"{cd[1, 1]:.12e}",
    }
    return "".join(f"{k:<8}= {v:>20}".ljust(80) for k, v in cards.items()) + "END".ljust(80)


def _ra_bounds(ra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row RA bounds; `ra_min > ra_max` marks a box crossing RA = 0."""
    lo, hi = ra.min(axis=1), ra.max(axis=1)
    wrapped = hi - lo > 180.0
    shifted = np.where(ra > 180.0, ra - 360.0, ra)
    lo = np.where(wrapped, shifted.min(axis=1) % 360.0, lo)
    hi = np.where(wrapped, shifted.max(axis=1), hi)
    return lo, hi
