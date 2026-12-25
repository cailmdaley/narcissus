"""Add point sources and Sérsic galaxies to a chip, each with the PSF of its own position.

The PSF is a linear model such as PSFEx's: basis images times polynomial terms of the pixel position,
and optionally a small shear and growth of its own for every object. Objects are drawn in batches with
`fast_jax`, in 0.2 ms each on one core, and their light is noiseless: noise, saturation, and the sky are
the caller's.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from multiprocessing import current_process
import os

import galsim
import numpy as np

from narcissus.images.fast_jax import psf_basis_coefficients, psf_basis_kspace, render_batch_psf_basis
from narcissus.survey.surveys.unions_conditions import psfex_terms

__all__ = ["MARGIN", "STAMPS", "ChipDrawer", "pin_worker", "stamp_index"]

STAMPS = ((65, 128), (129, 256), (255, 512))  # stamp side, FFT side
MARGIN = 128  # pixels off the chip from which objects still leave light on it


def stamp_index(mag: np.ndarray, hlr: np.ndarray) -> np.ndarray:
    """Index in `STAMPS` of the stamp that holds a galaxy of AB magnitude ``mag`` and half-light radius ``hlr`` [arcsec]."""
    return np.where((hlr > 1.2) | ((mag < 19.5) & (hlr > 0.5)), 2, np.where((hlr > 0.5) | (mag < 21), 1, 0))


def pin_worker() -> None:
    """Keep a pool's worker on one core, as its initializer. JAX would otherwise open a thread per core of the node in each.

    NumPy opens its threads on import, before this runs: set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 yourself."""
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cores[current_process()._identity[0] % len(cores)]})


class ChipDrawer:
    """Draws objects on one chip.

    Parameters
    ----------
    header : Mapping
        FITS header of the chip, with its size and WCS.
    basis : (B, P, P) array
        The PSF model's images on the chip's pixels, pixel response included.
    frame : sequence of 4 floats
        Zero point and scale of the polynomial in x, then in y, as in `psfex_terms`.
    """

    def __init__(self, header: Mapping, basis: np.ndarray, frame: Sequence[float]):
        self.nx, self.ny = header["NAXIS1"], header["NAXIS2"]
        basis = np.asarray(basis, np.float32)
        self.frame, self.basis_flux = frame, basis.sum((1, 2))
        wcs = galsim.GSFitsWCS(header=header)
        jacobian = lambda x, y: wcs.local(galsim.PositionD(x, y)).getMatrix()
        # The WCS Jacobian at any pixel: a quadratic through nine places on the chip.
        self.half = (self.nx / 2, self.nx / 2, self.ny / 2, self.ny / 2)
        x, y = (g.ravel() for g in np.meshgrid([0, self.nx / 2, self.nx], [0, self.ny / 2, self.ny]))
        self.jac = np.linalg.lstsq(psfex_terms(self.half, x, y, 6), [jacobian(*p).ravel() for p in zip(x, y)])[0]
        middle = jacobian(self.nx / 2, self.ny / 2)
        self.basis_k = {fft: psf_basis_kspace(basis, middle, fft) for _, fft in STAMPS}

    def psf_coefficients(self, x: np.ndarray, y: np.ndarray, distortion: np.ndarray | None = None) -> np.ndarray:
        """The PSFs at 1-based pixels ``x, y`` as coefficients on ``basis_k``, for `render_batch_psf_basis`."""
        terms = psfex_terms(self.frame, x, y, len(self.basis_flux))
        if distortion is None:  # without the images of the model's distortions, which follow its own in ``basis_k``
            return psf_basis_coefficients(self.basis_flux, terms, np.zeros((len(terms), 3)))[:, : terms.shape[1]].astype(np.float32)
        return psf_basis_coefficients(self.basis_flux, terms, distortion).astype(np.float32)

    def stamps(
        self,
        x: np.ndarray,
        y: np.ndarray,
        flux: np.ndarray,
        size: np.ndarray,
        sersic: tuple[np.ndarray, ...] | None = None,
        distortion: np.ndarray | None = None,
        batch: int = 128,
        cutouts: tuple | None = None,
    ) -> Iterator[tuple[int, tuple[slice, slice], np.ndarray]]:
        """Yield ``(object, pixels, light)`` for every object that reaches the chip, ``light`` cut to it.

        ``x, y`` are 1-based pixels and ``size`` indexes `STAMPS`. ``sersic = (hlr, n, g1, g2)`` has the
        half-light radius in arcsec and the shape in the sky frame; None draws point sources.
        ``cutouts = (images, psfs, matrix, scale)`` draws galaxies seen by a sharper telescope, as in
        `cutouts.cutout_kspace`; ``flux`` then multiplies the images.
        ``distortion`` ``(N, 3)`` shears each object's PSF by ``(g1, g2)`` and grows its area by ``dT/T``."""
        coef = self.psf_coefficients(x, y, distortion)
        ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
        jac = (psfex_terms(self.half, x, y, 6) @ self.jac).reshape(-1, 2, 2).astype(np.float32)
        for s, (side, fft) in enumerate(STAMPS):
            half = side // 2
            reaches = (ix > -half) & (ix <= self.nx + half) & (iy > -half) & (iy <= self.ny + half)
            todo = np.flatnonzero((size == s) & reaches)
            nb = batch >> (2 * s)
            for k in range(0, len(todo), nb):
                i = todo[k : k + nb]
                j = np.resize(i, nb)  # a fixed batch length compiles once; the repeats are dropped below
                f = lambda v: np.asarray(v[j], np.float32)
                drawn = render_batch_psf_basis(f(flux), f(x - ix), f(y - iy), coef[j], self.basis_k[fft][: coef.shape[1]],
                                               None if sersic is None else tuple(f(v) for v in sersic), jac[j],
                                               nx=side, ny=side, fft_size=fft,
                                               cutouts=None if cutouts is None else (*map(f, cutouts[:3]), cutouts[3]))
                for obj, light in zip(i, np.asarray(drawn)):
                    x0, y0 = ix[obj] - 1 - half, iy[obj] - 1 - half
                    xl, xh, yl, yh = max(0, x0), min(self.nx, x0 + side), max(0, y0), min(self.ny, y0 + side)
                    yield obj, (slice(yl, yh), slice(xl, xh)), light[yl - y0 : yh - y0, xl - x0 : xh - x0]

    def add(self, canvas: np.ndarray, *objects, **options) -> None:
        """Add the light of the objects of `stamps` to ``canvas``."""
        for _, pixels, light in self.stamps(*objects, **options):
            canvas[pixels] += light
