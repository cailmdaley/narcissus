"""Smooth wings for a PSF model fitted to pixels.

A PSFEx model's images carry the pixel noise of the stars they were fitted to. A bright star drawn
with one shows that noise as speckles above the sky, which a real star does not have.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# @sc [decision:images_and_psf.drawn_psf_wings]
WING_SLOPE = 3.6667  # 11/3
_KNOTS = np.array([4.0, 5.5, 7.5, 10.0])  # pixels
_FIT, _BLEND, _FADE = (4.0, 18.0), (5.0, 9.0), (6.0, 9.0)  # pixels


def _step(r: np.ndarray, start: float, stop: float) -> np.ndarray:
    w = np.clip((r - start) / (stop - start), 0, 1)
    return w * w * (3 - 2 * w)


@lru_cache(maxsize=8)
def _wing_terms(side: int) -> tuple[np.ndarray, np.ndarray]:
    """Radius in pixels, ``(side, side)``, and the terms of a smooth wing on that grid."""
    y, x = np.mgrid[:side, :side] - (side - 1) // 2
    r, angle = np.maximum(np.hypot(x, y), 0.5), np.arctan2(y, x)
    radial = [np.interp(np.log(r), np.log(_KNOTS), v) * (r / _KNOTS[-1]) ** -WING_SLOPE for v in np.eye(len(_KNOTS))]
    angular = [np.ones_like(r)] + [f(m * angle) for m in (1, 2) for f in (np.cos, np.sin)]
    return r, np.array([a * b for a in radial for b in angular])


def smooth_wings(basis, side: int = 65) -> np.ndarray:
    """The basis images of a linear PSF model with the same core and noiseless wings, ``(B, side, side)``.

    ``basis`` is ``(B, P, P)`` with odd ``P``, about one image pixel per sample, and its first image
    is the PSF at the middle of the chip (a UNIONS PSFEx model). Beyond 9 pixels from the center that
    image becomes ``r**(-11/3)``, the wing of atmospheric turbulence, times an offset, a dipole and a
    quadrupole in angle; inside 5 pixels it is untouched, and between them the two are blended. The
    fit uses 4 to 18 pixels and lets the slope differ from 11/3 inside 10. The other images, how the
    PSF changes across the chip, fade to zero between 6 and 9 pixels: beyond them real stars show no
    change, and the images hold only noise. Not differentiable."""
    basis = np.asarray(basis, float)
    n = basis.shape[-1]
    r, terms = _wing_terms(n)
    k = (r >= _FIT[0]) & (r < _FIT[1])
    coefficients = np.linalg.lstsq(terms[:, k].T, basis[0, k], rcond=None)[0]
    r, terms = _wing_terms(side)
    out = np.pad(basis, ((0, 0), *[((side - n) // 2,) * 2] * 2))
    w = _step(r, *_BLEND)
    out[0] = (1 - w) * out[0] + w * np.tensordot(coefficients, terms, 1)
    out[1:] *= 1 - _step(r, *_FADE)
    return out
