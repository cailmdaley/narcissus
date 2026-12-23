"""Turn a noise-free drawn chip into one like those CFHT delivers.

A delivered MegaCam chip is a map of integers in ADU: the sources on a sky of a few hundred ADU,
photon noise at the gain of each half of the chip, read noise, cosmic rays, and a ceiling. Pipelines
that find cosmic rays and build weight maps themselves need all of these.

All randomness comes from the arguments, one normal deviate per pixel, so images of the same sky with
another shear keep the same noise and the same cosmic rays.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

__all__ = ["CEILING", "amplifiers", "as_delivered", "cosmic_rays", "sky_level"]

CEILING = 32760  # largest value in a delivered MegaCam chip [ADU]; its header's SATURATE says 65535


def amplifiers(header: Mapping, nx: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Gain [electrons/ADU] and read noise [electrons] of every column of a trimmed MegaCam chip."""
    half = nx // 2
    return tuple(np.repeat([float(header[key + amp]) for amp in "AB"], half) for key in ("GAIN", "RDNOISE"))


def sky_level(rms: float, gain: np.ndarray, read_noise: np.ndarray) -> float:
    """Sky [ADU] whose photon noise, with the read noise, gives a chip the noise ``rms`` [ADU]."""
    return float((rms**2 - np.mean((read_noise / gain) ** 2)) / np.mean(1 / gain))


def cosmic_rays(library: Mapping[str, np.ndarray], rng: np.random.Generator, shape: tuple[int, int] = (4612, 2048)) -> np.ndarray:
    """One chip's cosmic rays at random pixels, in units of the sky noise.

    ``library`` holds patches cut around real cosmic rays, one after the other: their ``light``,
    ``core`` (the ray's own pixels), and ``shape``. ``n_per_ccd`` is the number of rays on real chips
    with ``good`` usable pixels, and ``size_all`` the pixel counts of all real rays. The number of
    rays and their sizes follow these last three.
    """
    ny, nx = shape
    side = library["shape"]
    start = np.concatenate([[0], np.cumsum(side.prod(1))])
    size = np.add.reduceat(library["core"].astype(int), start[:-1])
    order = np.argsort(size, kind="stable")
    chip = rng.integers(len(library["n_per_ccd"]))
    n = round(library["n_per_ccd"][chip] * ny * nx / library["good"][chip])
    want = np.clip(rng.choice(library["size_all"], n), size.min(), size.max())
    low, high = (np.searchsorted(size[order], want, s) for s in ("left", "right"))
    # A size that no patch has takes the next larger one.
    patch = order[np.minimum(low + (rng.random(n) * np.maximum(high - low, 1)).astype(int), len(order) - 1)]
    out = np.zeros((ny, nx), np.float32)
    for i, y, x in zip(patch, rng.integers(0, ny, n), rng.integers(0, nx, n)):
        light = library["light"][start[i] : start[i + 1]].reshape(side[i])[: ny - y, : nx - x]
        out[y : y + light.shape[0], x : x + light.shape[1]] += light
    return out


def as_delivered(
    light: np.ndarray, sky: float, gain: np.ndarray, read_noise: np.ndarray, normal: np.ndarray, rays: np.ndarray | float = 0.0
) -> np.ndarray:
    """The delivered chip, in integer ADU, of sources with the noise-free ``light`` [ADU].

    Parameters
    ----------
    light : (ny, nx) array
        The drawn sources [ADU].
    sky : float
        Sky level [ADU], for example from `sky_level`.
    gain, read_noise : (nx,) arrays
        Per column, from `amplifiers`.
    normal : (ny, nx) array
        Unit normal deviates; reuse them to repeat the noise.
    rays : (ny, nx) array, optional
        Light of the cosmic rays [ADU]: `cosmic_rays` times the sky noise.
    """
    expected = light + sky
    noise = np.sqrt(np.maximum(expected, 0) / gain + (read_noise / gain) ** 2)
    return np.clip(np.rint(expected + noise * normal + rays), 0, CEILING).astype(np.int16)
