"""Stars as MegaCam records them outside the PSF's core: wide light, spikes, reflections, and bled charge.

Beyond about 30 pixels a star's light per unit of its flux is the same for every star of an exposure,
apart from a reflection that moves with the star's place in the field. Two numbers change from one
exposure to the next, the strength of the turbulent wing and that of a halo; the others belong to the
camera. All were measured on 19 UNIONS r-band exposures.
"""

from __future__ import annotations

import numpy as np

from narcissus.images.chip import ChipDrawer

__all__ = ["HALOS", "add_stars", "bleed", "star_light", "wing_of"]

UNIT = 1e-8  # of the star's flux in one pixel; every light below is in it, and every length in pixels
# @sc [decision:images_and_psf.bright_star_light]
HALO_SLOPE = 2.39
SHELF, SHELF_SCALE = 1.15, 560.0  # exponential
DISC, DISC_RADIUS, DISC_SHIFT = 1.0, 265.0, 0.0062  # reflection; its shift is a fraction of the way to the field's center
SPIKE, SPIKE_SLOPE, SPIKE_SCALE = 580.0, 1.36, 128.0  # each arm's light in one pixel of its length
SPIKE_WIDTH, SPIKE_SPREAD = 2.82, 0.015
# @sc [decision:images_and_psf.bright_star_light]
FULL_WELL = 1.3e5  # charge a pixel holds before it spills [ADU]
JOIN = (22.0, 32.0)  # the PSF model's light gives way to this one
# The halo of each of the 19 exposures, to draw from for an exposure without a measured one.
HALOS = (6.7, 9.1, 10.9, 10.9, 11.1, 11.2, 11.4, 11.6, 11.6, 17.4, 17.7, 18.9, 21.4, 22.5, 24.8, 26.0, 26.5, 29.5, 30.9)
SPIKE_START = (9.0, 16.0)  # `smooth_wings` keeps the spikes inside


def _step(r, lo, hi):
    w = np.clip((r - lo) / (hi - lo), 0, 1)
    return w * w * (3 - 2 * w)


def _smooth(r, wing, halo):
    r = np.maximum(r, 1.0)
    return wing * (r / 30) ** (-11 / 3) + halo * (r / 60) ** -HALO_SLOPE + SHELF * np.exp(-r / SHELF_SCALE)


def _spike(along, across):
    """One line of the cross: a surface brightness whose integral across is ``SPIKE (r/100)**-slope / (1 + (r/scale)**2)``."""
    along = np.maximum(np.abs(along), 1.0)
    width = SPIKE_WIDTH + SPIKE_SPREAD * along
    line = SPIKE * (along / 100) ** -SPIKE_SLOPE / (1 + (along / SPIKE_SCALE) ** 2)
    return line * 2 / (np.pi * width) / (1 + (across / width) ** 2) ** 2


def wing_of(psf_light: float, halo: float) -> float:
    """The wing that, with ``halo``, gives a star the ``psf_light`` of its PSF model at 30 pixels [1e-8 of the flux per pixel]."""
    return max(psf_light - float(_smooth(30.0, 0.0, halo)) - DISC, 0.0)


def star_light(dx: np.ndarray, dy: np.ndarray, wing: float, halo: float, center: tuple[float, float]) -> np.ndarray:
    """Light of a star outside its PSF's core, as a fraction of its flux per pixel.

    Parameters
    ----------
    dx, dy : arrays
        Pixels from the star along the chip's rows and columns; they broadcast.
    wing, halo : float
        The exposure's two numbers: the turbulent wing at 30 pixels and the halo at 60, in 1e-8 of the flux per pixel.
    center : (float, float)
        Pixels from the star to the center of the field.
    """
    r = np.hypot(dx, dy)
    smooth = _smooth(r, wing, halo)
    disc = DISC / (1 + np.exp(np.clip((np.hypot(dx - DISC_SHIFT * center[0], dy - DISC_SHIFT * center[1]) - DISC_RADIUS) / 4, -50, 50)))
    cross = _spike(dx, dy) + _spike(dy, dx)
    return UNIT * ((smooth + disc) * _step(r, *JOIN) + cross * _step(r, *SPIKE_START))


def add_stars(
    canvas: np.ndarray,
    drawer: ChipDrawer,
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    wing: float,
    halo: float,
    center: tuple[float, float],
    distortion: np.ndarray | None = None,
    faintest: float = 0.3,
) -> None:
    """Add bright stars to a chip: the drawer's PSF inside, `star_light` outside.

    ``x, y`` are 1-based pixels, also off the chip, and ``center`` is the field's center in the same
    frame. A star is drawn out to where its light falls below ``faintest`` [the unit of ``flux``]. The
    PSF model should have smooth wings (`narcissus.images.psf.smooth_wings`). The charge does not
    bleed yet: call `bleed` when everything is on the chip."""
    ny, nx = canvas.shape
    x, y, flux = (np.asarray(v, float) for v in (x, y, flux))
    if len(x) == 0:
        return
    for i, (rows, columns), light in drawer.stamps(x, y, flux, np.zeros(len(x), int), distortion=distortion):
        r = np.hypot(np.arange(columns.start, columns.stop) + 1 - x[i], np.arange(rows.start, rows.stop)[:, None] + 1 - y[i])
        canvas[rows, columns] += light * (1 - _step(r, *JOIN))
    radius = np.geomspace(JOIN[1], 20000, 400)
    profile = UNIT * (_smooth(radius, wing, halo) + DISC * (radius < 1.5 * DISC_RADIUS) + _spike(radius, 0.0))
    for a, b, f in zip(x, y, flux):
        reach = radius[np.searchsorted(-f * profile, -faintest).clip(0, len(radius) - 1)]
        x0, x1, y0, y1 = (int(np.clip(v, 0, n)) for v, n in ((a - reach, nx), (a + reach, nx), (b - reach, ny), (b + reach, ny)))
        if x0 < x1 and y0 < y1:
            dx = (np.arange(x0, x1) + 1 - a).astype(np.float32)
            dy = (np.arange(y0, y1) + 1 - b).astype(np.float32)[:, None]
            canvas[y0:y1, x0:x1] += f * star_light(dx, dy, wing, halo, (center[0] - a, center[1] - b))


def bleed(image: np.ndarray, full_well: float = FULL_WELL) -> np.ndarray:
    """A copy of ``image``, sky included, in which no pixel holds more than ``full_well``.

    The excess of a run of overfull pixels fills its column evenly upward and downward, and is lost at
    the chip's edges. Delivered images then clip at `narcissus.images.delivered.CEILING`."""
    out = np.array(image, float)
    for c in np.flatnonzero((out > full_well).any(0)):
        column = out[:, c]
        while (over := np.flatnonzero(column > full_well)).size:
            low = high = over[0]
            while high + 1 < len(column) and column[high + 1] >= full_well:
                high += 1
            excess = (column[low : high + 1] - full_well).sum()
            column[low : high + 1] = full_well
            for side in (column[high + 1 :], column[:low][::-1]):
                room = np.cumsum(np.maximum(full_well - side, 0))
                n = np.searchsorted(room, excess / 2)
                left = excess / 2 - (room[n - 1] if n else 0)
                side[:n] = np.maximum(side[:n], full_well)
                if n < len(side):
                    side[n] += left
    return out.astype(image.dtype)
