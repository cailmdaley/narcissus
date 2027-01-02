"""Turn a noise-free drawn chip into one like those CFHT delivers.

A delivered MegaCam chip is a map of integers in ADU: the sources on a sky of a few hundred ADU,
photon noise, read noise, cosmic rays, and a ceiling. Pipelines
that find cosmic rays and build weight maps themselves need all of these.

All randomness comes from the arguments, one normal deviate per pixel, so images of the same sky with
another shear keep the same noise and the same cosmic rays.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2

from narcissus.survey.surveys.unions_conditions import CCD_NX, CCD_NY, GAIN, OVERSCAN_X, READ_NOISE

__all__ = [
    "BRIGHTER_FATTER_SLOPE",
    "CEILING",
    "COSMIC_RAY_DEAD_TIME",
    "COSMIC_RAY_REF_EXPTIME",
    "MEGACAM_UNTRIMMED_SHAPE",
    "SAT_TRAIL_CCD_RATE",
    "SKY_SLOPE_MEDIAN",
    "apply_serial_cti",
    "as_delivered",
    "brighter_fatter_dt",
    "cosmic_rays",
    "pad_megacam_untrimmed",
    "paired_sky_noise",
    "pixel_noise",
    "satellite_trails",
    "sky_gradient",
    "sky_level",
    "sky_photon_noise",
    "slow_sky",
]

CEILING = 32760  # largest value in a delivered MegaCam chip [ADU]; its header's SATURATE says 65535
# @sc [decision:images_and_psf.cosmic_ray_charge_and_number]
COSMIC_RAY_REF_EXPTIME = 198.0  # exposure time [s] of the numbers of rays in a library
# @sc [decision:images_and_psf.cosmic_ray_charge_and_number]
# Rays also land while the chip waits and reads out (40 s): real exposures of 100 to 300 s hold as many
# as if each lasted 46 s longer (34 to 59 s).
COSMIC_RAY_DEAD_TIME = 45.0
# Median fractional sky slope across a MegaCam CCD (4.6% peak-to-peak; 8% at 95th percentile).
SKY_SLOPE_MEDIAN = 0.046
SKY_SLOPE_LOG_SIGMA = 0.34
# Unevenness of a real chip's sky: a sum of Gaussian correlations, each with its scale [pixels] and its variance over
# that of the pixels' white noise.
# @sc [decision:images_and_psf.drawn_pixel_noise]
SLOW_SKY = ((2.0, 1.4e-3), (6.0, 4.0e-4), (25.0, 3.5e-4))
# Drawn satellite trails per MegaCam CCD (~2.3% flagged by weightmask STREAK after ~45% detection efficiency on faint/short trails).
SAT_TRAIL_CCD_RATE = 0.045
# Physical flux-linear brighter-fatter PSF area slope d(ln T)/dx_bf [mag^-1 at mag=20], matching ShapePipe gp_kernel.
BRIGHTER_FATTER_SLOPE = -2.9e-4
_BF_MAG_REF = 20.0
_BF_NORM = 0.4 * float(np.log(10.0))
MEGACAM_UNTRIMMED_SHAPE = (4644, 2112)
_COSMIC_RAY_INDEX_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int] | None = None


def sky_level(rms: float, gain: float = GAIN) -> float:
    """Sky [ADU] whose photon noise, with the read noise, gives blank pixels the noise ``rms`` [ADU]."""
    return gain * rms**2 - READ_NOISE**2 / gain


def pixel_noise(light: np.ndarray, rms: float) -> np.ndarray:
    """Noise [ADU] of pixels with the light ``light`` [ADU] of sources, on a chip whose blank pixels have ``rms``.

    ``rms`` is the white noise alone, as `unions_conditions.sky_stats` measures it."""
    return np.sqrt(rms**2 + np.maximum(light, 0) / GAIN)


def sky_photon_noise(rms: float, rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Zero-mean blank-sky noise [ADU] from Poisson sky photoelectrons plus Gaussian read noise.

    Produces blank-pixel standard deviation ``rms`` and physical MegaCam Poisson skewness
    (``lam / (lam + READ_NOISE**2)**1.5``, about 0.04–0.06 on UNIONS ``r`` exposures), so sky
    estimators like ``2.5 median - 1.5 mean`` experience the same skewness offset as real chips.
    Falls back to Gaussian noise when ``sky_level(rms) <= 0``.
    """
    lam = GAIN * sky_level(rms)
    if lam <= 0.0:
        return (np.float32(rms) * rng.standard_normal(shape, dtype=np.float32)).astype(np.float32)
    sky_e = rng.poisson(lam, size=shape).astype(np.float32) - np.float32(lam)
    read_e = np.float32(READ_NOISE) * rng.standard_normal(shape, dtype=np.float32)
    return ((sky_e + read_e) / np.float32(GAIN)).astype(np.float32)


@lru_cache(maxsize=2)
def _slow_sky_amplitude(shape: tuple[int, int]) -> np.ndarray:
    """Square root of the power of `SLOW_SKY` at the frequencies of ``rfft2``."""
    ky, kx = 2 * np.pi * np.fft.fftfreq(shape[0])[:, None], 2 * np.pi * np.fft.rfftfreq(shape[1])
    k2 = ky**2 + kx**2
    return np.sqrt(sum(a * 2 * np.pi * s**2 * np.exp(-0.5 * k2 * s**2) for s, a in SLOW_SKY)).astype(np.float32)


# @sc [decision:images_and_psf.drawn_pixel_noise]
def slow_sky(rms: float, rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Uneven sky [ADU] of one chip whose white noise is ``rms``: a Gaussian field with the correlations `SLOW_SKY`."""
    full = tuple(next_fast_len(n + 75, real=True) for n in shape)  # opposite edges are neighbors in the transform
    white = rng.standard_normal(full, dtype=np.float32)
    return np.float32(rms) * irfft2(rfft2(white) * _slow_sky_amplitude(full), full)[: shape[0], : shape[1]]


def paired_sky_noise(sky_noise: np.ndarray, rms: float) -> np.ndarray:
    """Anti-correlated partner of ``sky_noise`` that preserves positive Poisson skewness.

    Negating skewed photon noise alone flips its skewness to ``-s``. Adding the zero-mean
    quadratic term ``(s / 3) * (x**2 / rms - rms)`` keeps mean zero, restores skewness ``+s``
    (where ``s = lam / (lam + READ_NOISE**2)**1.5``), and cancels linear noise in the pair.
    """
    lam = GAIN * sky_level(rms)
    if lam <= 0.0:
        return -sky_noise
    s = np.float32(lam / (lam + READ_NOISE**2) ** 1.5)
    r = np.float32(rms)
    return (-sky_noise + (s / np.float32(3.0)) * (sky_noise * sky_noise / r - r)).astype(np.float32)


def _cosmic_ray_index(library: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Offsets and size-sorted indices into ``library``, cached by array object identity when reused across chips."""
    global _COSMIC_RAY_INDEX_CACHE
    side = library["shape"]
    core = library["core"]
    cached = _COSMIC_RAY_INDEX_CACHE
    if cached is not None and cached[0] is side and cached[1] is core:
        return cached[2], cached[3], cached[4], cached[5], cached[6]
    start = np.concatenate([[0], np.cumsum(side.prod(1))])
    size = np.add.reduceat(core, start[:-1], dtype=np.intp)
    order = np.argsort(size, kind="stable")
    size_sorted = size[order]
    smin, smax = int(size_sorted[0]), int(size_sorted[-1])
    _COSMIC_RAY_INDEX_CACHE = (side, core, start, size_sorted, order, smin, smax)
    return start, size_sorted, order, smin, smax


# @sc [decision:images_and_psf.cosmic_ray_charge_and_number]
def cosmic_rays(
    library: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    shape: tuple[int, int] = (CCD_NY, CCD_NX),
    *,
    scale: float = 1.0,
    rms: float | None = None,
) -> np.ndarray:
    """One chip's cosmic rays at random pixels, in units of the sky noise.

    ``library`` holds patches cut around real cosmic rays, one after the other: their ``light``,
    ``core`` (the ray's own pixels), and ``shape``. ``n_per_ccd`` is the number of rays on real chips
    with ``good`` usable pixels, and ``size_all`` the pixel counts of all real rays. The number of
    rays and their sizes follow these last three, multiplied by ``scale``, the exposure time over
    ``COSMIC_RAY_REF_EXPTIME``.

    The charge of a ray doesn't depend on the sky. A library with the key ``rms`` holds light in
    units of that noise [ADU]: give the chip's own noise as ``rms``, and a ray has the same charge on every
    chip. Such a library also counts the rays of `COSMIC_RAY_DEAD_TIME`, and its rays land on the chip and around
    it, so long tracks cross the edges. A library without the key holds short rays in units of any
    chip's noise, and draws the same rays as in the UNIONS calibration pairs.
    """
    ny, nx = shape
    side = library["shape"]
    light_all = library["light"]
    start, size_sorted, order, size_min, size_max = _cosmic_ray_index(library)
    pad = int(side.max())
    physical = "rms" in library
    reach = pad if physical else 0
    if physical:
        scale = (scale * COSMIC_RAY_REF_EXPTIME + COSMIC_RAY_DEAD_TIME) / (COSMIC_RAY_REF_EXPTIME + COSMIC_RAY_DEAD_TIME)
    chip = rng.integers(len(library["n_per_ccd"]))
    n = round(library["n_per_ccd"][chip] * (ny + reach) * (nx + reach) / library["good"][chip] * float(scale))
    want = np.clip(rng.choice(library["size_all"], n), size_min, size_max)
    low, high = (np.searchsorted(size_sorted, want, s) for s in ("left", "right"))
    # A size that no patch has takes the next larger one.
    patch = order[np.minimum(low + (rng.random(n) * np.maximum(high - low, 1)).astype(int), len(order) - 1)]
    out = np.zeros((ny + reach + pad, nx + reach + pad), np.float32)
    for i, y, x in zip(patch, rng.integers(0, ny + reach, n), rng.integers(0, nx + reach, n)):
        h, w = side[i]
        out[y : y + h, x : x + w] += light_all[start[i] : start[i + 1]].reshape(h, w)
    out = out[reach : reach + ny, reach : reach + nx]
    return out * np.float32(library["rms"] / rms) if physical else out


def as_delivered(
    light: np.ndarray,
    rms: float,
    sky: float,
    normal: np.ndarray,
    rays: np.ndarray | float = 0.0,
    sky_noise: np.ndarray | None = None,
) -> np.ndarray:
    """The delivered chip, in integer ADU, of sources with the noise-free ``light`` [ADU].

    Parameters
    ----------
    light : (ny, nx) array
        The drawn sources [ADU].
    rms : float
        Noise of the chip's blank pixels [ADU], as in `pixel_noise`.
    sky : float
        Sky level [ADU], for example `sky_level` of the exposure's median ``rms``.
    normal : (ny, nx) array
        Unit normal deviates; reuse them to repeat the noise (used for source shot noise when
        ``sky_noise`` is supplied, or for full pixel noise otherwise).
    rays : (ny, nx) array, optional
        Light of the cosmic rays [ADU]: `cosmic_rays` times ``rms``.
    sky_noise : (ny, nx) array, optional
        Zero-mean blank-sky noise [ADU] with standard deviation ``rms``, such as from
        `sky_photon_noise`; reuse it across shear arms alongside ``normal`` for paired noise.
    """
    if sky_noise is None:
        noise = pixel_noise(light, rms) * normal
    else:
        noise = sky_noise + np.sqrt(np.maximum(light, 0) / GAIN) * normal
    return np.clip(np.rint(light + sky + noise + rays), 0, CEILING).astype(np.int16)


def brighter_fatter_dt(mag: np.ndarray | float, slope: float = BRIGHTER_FATTER_SLOPE) -> np.ndarray:
    """Flux-linear brighter-fatter PSF area growth ``dT/T`` relative to zero flux (``F -> 0``).

    Follows ShapePipe's ``gp_kernel.flux_linear_bf_coord`` convention, where ``x_bf(mag) =
    (1 - 10**(-0.4 * (mag - 20))) / (0.4 ln 10)`` has asymptote ``x_bf(inf) = 1 / (0.4 ln 10)``, so
    ``dT/T = slope * (x_bf(mag) - x_bf(inf)) = -slope * 10**(-0.4 * (mag - 20)) / (0.4 ln 10)``.
    With negative ``slope`` (``-2.9e-4``), brighter stars grow larger and faint sources approach zero.
    """
    dm = np.clip(np.asarray(mag, dtype=np.float64) - _BF_MAG_REF, -2.5, 10.0)
    return (-float(slope) / _BF_NORM) * np.power(10.0, -0.4 * dm)


def sky_gradient(
    level: float,
    rng: np.random.Generator,
    shape: tuple[int, int] = (CCD_NY, CCD_NX),
    *,
    slope: Sequence[float] | None = None,
) -> np.ndarray:
    """Zero-mean 2D planar sky gradient across a chip [ADU].

    When ``slope = (sx, sy)`` is provided, ``sx`` and ``sy`` are fractional sky changes across the
    chip's width and height (for example fitted to a real donor exposure). Otherwise draws a random
    direction and log-normal amplitude with median ``SKY_SLOPE_MEDIAN`` (4.6%, 95th percentile ~8%).
    """
    ny, nx = shape
    if level <= 0.0:
        return np.zeros((ny, nx), dtype=np.float32)
    if slope is None:
        amp = float(SKY_SLOPE_MEDIAN * np.exp(rng.normal(0.0, SKY_SLOPE_LOG_SIGMA)))
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        sx, sy = amp * np.cos(theta), amp * np.sin(theta)
    else:
        sx, sy = float(slope[0]), float(slope[1])
    if sx == 0.0 and sy == 0.0:
        return np.zeros((ny, nx), dtype=np.float32)
    u = np.linspace(-0.5, 0.5, nx, dtype=np.float32)
    v = np.linspace(-0.5, 0.5, ny, dtype=np.float32)
    return (np.float32(level * sx) * u[None, :] + np.float32(level * sy) * v[:, None]).astype(np.float32)


def satellite_trails(
    rms: float,
    rng: np.random.Generator,
    shape: tuple[int, int] = (CCD_NY, CCD_NX),
    *,
    rate: float = SAT_TRAIL_CCD_RATE,
) -> np.ndarray | float:
    """Linear satellite trails across a chip [ADU], at the real MegaCam rate (``~1/50`` CCDs).

    Returns ``0.0`` when no trail lands on the chip, avoiding a full-chip allocation on 98% of CCDs.
    Each trail has a uniform orientation, Gaussian transverse profile with ``sigma`` in ``[1.5, 5.0]``
    pixels, and peak surface brightness log-uniform in ``[3, 25] * rms``.
    """
    if rate <= 0.0 or rms <= 0.0:
        return 0.0
    n = int(rng.poisson(rate))
    if n == 0:
        return 0.0
    ny, nx = shape
    out = np.zeros((ny, nx), dtype=np.float32)
    for _ in range(n):
        x0 = float(rng.uniform(0.0, nx))
        y0 = float(rng.uniform(0.0, ny))
        theta = float(rng.uniform(0.0, np.pi))
        sigma = float(rng.uniform(1.5, 5.0))
        peak = float(rms * 10.0 ** rng.uniform(np.log10(3.0), np.log10(25.0)))
        nx_dir, ny_dir = -np.sin(theta), np.cos(theta)
        half_w = 5.0 * sigma
        # Evaluate only rows/columns within 5 sigma of the line.
        if abs(nx_dir) >= abs(ny_dir):
            y = np.arange(ny, dtype=np.float32)
            xc = x0 - (y - y0) * (ny_dir / nx_dir)
            dx_band = int(np.ceil(half_w / abs(nx_dir)))
            for yi in range(ny):
                lo = max(0, int(np.floor(xc[yi])) - dx_band)
                hi = min(nx, int(np.ceil(xc[yi])) + dx_band + 1)
                if lo < hi:
                    xs = np.arange(lo, hi, dtype=np.float32)
                    d = (xs - x0) * nx_dir + (yi - y0) * ny_dir
                    out[yi, lo:hi] += np.float32(peak) * np.exp(-0.5 * (d / np.float32(sigma)) ** 2)
        else:
            x = np.arange(nx, dtype=np.float32)
            yc = y0 - (x - x0) * (nx_dir / ny_dir)
            dy_band = int(np.ceil(half_w / abs(ny_dir)))
            for xi in range(nx):
                lo = max(0, int(np.floor(yc[xi])) - dy_band)
                hi = min(ny, int(np.ceil(yc[xi])) + dy_band + 1)
                if lo < hi:
                    ys = np.arange(lo, hi, dtype=np.float32)
                    d = (xi - x0) * nx_dir + (ys - y0) * ny_dir
                    out[lo:hi, xi] += np.float32(peak) * np.exp(-0.5 * (d / np.float32(sigma)) ** 2)
    return out


def _transfer_half_numpy(
    half: np.ndarray,
    sky: float,
    rho: float,
    edges: np.ndarray,
    volume: np.ndarray,
    inv_width: np.ndarray,
    *,
    p_capture: float = 0.25,
    tau: float = 1.2,
    n_prescan: float = 32.0,
) -> np.ndarray:
    """Vectorized-over-rows fallback matching ShapePipe's ``serial_cti._transfer_row``."""
    ny, nx = half.shape
    n_slices = len(volume)
    release = np.float32(1.0 - np.exp(-1.0 / tau))
    capture = np.float32(p_capture)
    kept = capture * (np.float32(1.0) - release)
    eq = kept / (release + kept)
    occ = np.zeros((ny, n_slices), dtype=np.float32)
    for k in range(n_slices):
        fill = np.clip((np.float32(sky) - edges[k]) * inv_width[k], np.float32(0.0), np.float32(1.0))
        occ[:, k] = fill * eq
    out = np.empty_like(half, dtype=np.float32)
    for j in range(nx):
        s = np.maximum(half[:, j], np.float32(0.0))
        dq = np.zeros(ny, dtype=np.float32)
        for k in range(n_slices):
            fill = np.clip((s - edges[k]) * inv_width[k], np.float32(0.0), np.float32(1.0))
            captured = np.where(fill > occ[:, k], capture * (fill - occ[:, k]), np.float32(0.0))
            held = occ[:, k] + captured
            released = held * release
            occ[:, k] = held - released
            dq += volume[k] * (released - captured)
        out[:, j] = np.maximum(s + np.float32((j + n_prescan) * rho) * dq, np.float32(0.0))
    return out


def apply_serial_cti(
    image: np.ndarray,
    ccd: int,
    *,
    sky: float | None = None,
    rms: float | None = None,
    rhos: Sequence[float] | None = None,
) -> np.ndarray:
    """Apply MegaCam forward serial CTI matching ShapePipe's ``serial_cti.correct_serial_cti``.

    Accepts a trimmed ``(4612, 2048)`` or untrimmed ``(4644, 2112)`` chip (float or int) and returns
    a ``float32`` copy with charge trailed away from each half-chip amplifier using ShapePipe's own
    ``RHO_BY_AMP[ccd]`` and forward transfer. Dead (``<= 0``) and saturated (``>= CEILING``) pixels
    are left untouched.
    """
    out = np.asarray(image, dtype=np.float32).copy()
    if out.shape == MEGACAM_UNTRIMMED_SHAPE:
        active = out[:CCD_NY, OVERSCAN_X:-OVERSCAN_X]
    elif out.shape == (CCD_NY, CCD_NX):
        active = out
    else:
        raise ValueError(f"Expected shape {(CCD_NY, CCD_NX)} or {MEGACAM_UNTRIMMED_SHAPE}, got {out.shape}")

    try:
        from shapepipe.modules.split_exp_package import serial_cti as cti

        pair_rho = cti.RHO_BY_AMP[ccd] if rhos is None else tuple(float(r) for r in rhos)
        use_numba = True
    except ImportError:
        if rhos is None:
            raise
        pair_rho = tuple(float(r) for r in rhos)
        cti = None
        use_numba = False

    middle = active.shape[1] // 2
    for half_slice, rho in zip((np.s_[:, :middle], np.s_[:, : middle - 1 : -1]), pair_rho):
        if rho <= 0.0:
            continue
        half = active[half_slice]
        if sky is None or rms is None:
            if use_numba:
                h_sky, h_rms = cti._sky(half)
            else:
                samp = half[::7, ::7].ravel()
                samp = samp[(samp > 0) & (samp < CEILING)]
                h_sky = float(np.median(samp)) if samp.size >= 10 else 300.0
                h_rms = max(float(1.4826 * np.median(np.abs(samp - h_sky))), 1.0) if samp.size >= 10 else 15.0
        else:
            h_sky, h_rms = float(sky), max(float(rms), 1.0)
        floor = float(h_sky) - 4.0 * float(h_rms)
        if use_numba:
            edges, volume, inv_width = cti._slices(floor)
            row_in = np.empty(half.shape[1], dtype=np.float32)
            row_out = np.empty(half.shape[1], dtype=np.float32)
            rho32, sky32 = np.float32(rho), np.float32(h_sky)
            for y in range(half.shape[0]):
                row = half[y]
                good = (row > 0) & (row < CEILING)
                row_in[:] = np.where(row <= 0, sky32, np.minimum(row, np.float32(CEILING)))
                cti._transfer_row(row_in, row_out, sky32, rho32, edges, volume, inv_width)
                row[good] = np.clip(row_out[good], np.float32(1.0), np.float32(CEILING - 1))
        else:
            f_lo = 20.0 if (floor < 20.0 or floor >= 18000.0) else floor
            step = (np.log(36000.0) - np.log(f_lo)) / 10
            edges = np.exp(np.log(f_lo) + np.arange(11) * step).astype(np.float32)
            volume = ((edges[1:] / 1000.0) ** 0.4 - (edges[:-1] / 1000.0) ** 0.4).astype(np.float32)
            inv_width = (1.0 / (edges[1:] - edges[:-1])).astype(np.float32)
            clean = np.where(half <= 0, np.float32(h_sky), np.minimum(half, np.float32(CEILING)))
            fwd = _transfer_half_numpy(clean, h_sky, rho, edges, volume, inv_width)
            good = (half > 0) & (half < CEILING)
            half[good] = np.clip(fwd[good], np.float32(1.0), np.float32(CEILING - 1))
    return out


def pad_megacam_untrimmed(
    science: np.ndarray,
    header: Any,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, Any]:
    """Embed a trimmed ``(4612, 2048)`` science array into untrimmed ``(4644, 2112)`` MegaCam geometry."""
    if science.shape != (CCD_NY, CCD_NX):
        raise ValueError(f"Expected trimmed shape {(CCD_NY, CCD_NX)}, got {science.shape}")
    full = np.zeros(MEGACAM_UNTRIMMED_SHAPE, dtype=science.dtype)
    if rng is not None and science.dtype == np.int16:
        # Realistic zero-mean overscan read noise [ADU] outside the active area.
        os_noise = np.rint(rng.normal(0.0, READ_NOISE / GAIN, size=MEGACAM_UNTRIMMED_SHAPE)).astype(np.int16)
        full[:] = os_noise
    full[:CCD_NY, OVERSCAN_X : OVERSCAN_X + CCD_NX] = science
    hdr = header.copy()
    if int(hdr.get("NAXIS1", CCD_NX)) == CCD_NX:
        hdr["CRPIX1"] = float(hdr["CRPIX1"]) + OVERSCAN_X
    hdr["NAXIS1"] = MEGACAM_UNTRIMMED_SHAPE[1]
    hdr["NAXIS2"] = MEGACAM_UNTRIMMED_SHAPE[0]
    hdr["DATASEC"] = f"[{OVERSCAN_X + 1}:{OVERSCAN_X + CCD_NX},1:{CCD_NY}]"
    return full, hdr
