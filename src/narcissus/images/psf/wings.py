"""Smooth wings for a PSF model fitted to pixels.

A PSFEx model's images carry the pixel noise of the stars they were fitted to. A bright star drawn
with one shows that noise as speckles above the sky, which a real star does not have.
"""

from __future__ import annotations

import numpy as np

# @sc [decision:images_and_psf.drawn_psf_wings]
WING_SLOPE = 3.6667  # 11/3
_KNOTS = np.array([4.0, 5.5, 7.5, 10.0])  # pixels
_FIT, _BLEND = (4.0, 18.0), (5.0, 9.0)  # pixels


def _wing_terms(side: int) -> tuple[np.ndarray, np.ndarray]:
    """Radius in pixels, ``(side, side)``, and the terms of a smooth wing on that grid."""
    y, x = np.mgrid[:side, :side] - (side - 1) // 2
    r, angle = np.maximum(np.hypot(x, y), 0.5), np.arctan2(y, x)
    radial = [np.interp(np.log(r), np.log(_KNOTS), v) * (r / _KNOTS[-1]) ** -WING_SLOPE for v in np.eye(len(_KNOTS))]
    angular = [np.ones_like(r)] + [f(m * angle) for m in (1, 2) for f in (np.cos, np.sin)]
    return r, np.array([a * b for a in radial for b in angular])


def smooth_wings(basis, side: int = 65) -> np.ndarray:
    """The basis images of a linear PSF model with the same core and noiseless wings, ``(B, side, side)``.

    ``basis`` is ``(B, P, P)`` with odd ``P``, about one image pixel per sample (a UNIONS PSFEx
    model). Beyond 9 pixels from the center each image becomes ``r**(-11/3)``, the wing of
    atmospheric turbulence, times an offset, a dipole and a quadrupole in angle; inside 5 pixels it
    is untouched, and between them the two are blended. The fit uses 4 to 18 pixels and lets the
    slope differ from 11/3 inside 10. The operation is linear, so smoothing the images smooths the
    PSF at every position. Not differentiable."""
    basis = np.asarray(basis, float)
    n = basis.shape[-1]
    r, terms = _wing_terms(n)
    k = (r >= _FIT[0]) & (r < _FIT[1])
    coefficients = np.linalg.lstsq(terms[:, k].T, basis[:, k].T, rcond=None)[0]
    r, terms = _wing_terms(side)
    w = np.clip((r - _BLEND[0]) / (_BLEND[1] - _BLEND[0]), 0, 1)
    w = w * w * (3 - 2 * w)
    return (1 - w) * np.pad(basis, ((0, 0), *[((side - n) // 2,) * 2] * 2)) + w * np.tensordot(coefficients.T, terms, 1)
