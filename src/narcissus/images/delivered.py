"""Turn a noise-free drawn chip into one like those CFHT delivers.

A delivered MegaCam chip is a map of integers in ADU: the sources on a sky of a few hundred ADU,
photon noise, read noise, cosmic rays, and a ceiling. Pipelines
that find cosmic rays and build weight maps themselves need all of these.

All randomness comes from the arguments, one normal deviate per pixel, so images of the same sky with
another shear keep the same noise and the same cosmic rays.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from narcissus.survey.surveys.unions_conditions import CCD_NX, CCD_NY, GAIN, READ_NOISE

__all__ = [
    "CEILING",
    "COSMIC_RAY_REF_EXPTIME",
    "as_delivered",
    "cosmic_rays",
    "paired_sky_noise",
    "pixel_noise",
    "sky_level",
    "sky_photon_noise",
]

CEILING = 32760  # largest value in a delivered MegaCam chip [ADU]; its header's SATURATE says 65535
COSMIC_RAY_REF_EXPTIME = 150.0  # reference exposure time [s] of `cosmic_rays.npz` (`n_per_ccd`)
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


def cosmic_rays(
    library: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    shape: tuple[int, int] = (CCD_NY, CCD_NX),
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """One chip's cosmic rays at random pixels, in units of the sky noise.

    ``library`` holds patches cut around real cosmic rays, one after the other: their ``light``,
    ``core`` (the ray's own pixels), and ``shape``. ``n_per_ccd`` is the number of rays on real chips
    with ``good`` usable pixels, and ``size_all`` the pixel counts of all real rays. The number of
    rays and their sizes follow these last three, multiplied by ``scale`` (for example
    ``exptime / COSMIC_RAY_REF_EXPTIME``).
    """
    ny, nx = shape
    side = library["shape"]
    light_all = library["light"]
    start, size_sorted, order, size_min, size_max = _cosmic_ray_index(library)
    chip = rng.integers(len(library["n_per_ccd"]))
    n = round(library["n_per_ccd"][chip] * ny * nx / library["good"][chip] * float(scale))
    want = np.clip(rng.choice(library["size_all"], n), size_min, size_max)
    low, high = (np.searchsorted(size_sorted, want, s) for s in ("left", "right"))
    # A size that no patch has takes the next larger one.
    patch = order[np.minimum(low + (rng.random(n) * np.maximum(high - low, 1)).astype(int), len(order) - 1)]
    out = np.zeros((ny, nx), np.float32)
    for i, y, x in zip(patch, rng.integers(0, ny, n), rng.integers(0, nx, n)):
        light = light_all[start[i] : start[i + 1]].reshape(side[i])[: ny - y, : nx - x]
        out[y : y + light.shape[0], x : x + light.shape[1]] += light
    return out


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
