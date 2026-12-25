"""Add point sources and Sérsic galaxies to a chip, each with the PSF of its own position.

The PSF is a linear model such as PSFEx's: basis images times polynomial terms of the pixel position,
and optionally a small shear and growth of its own for every object. Objects are drawn in batches with
`fast_jax`, and their light is noiseless: noise, saturation, and the sky are the caller's.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from multiprocessing import current_process
import os

import galsim
import jax.numpy as jnp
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
        middle = np.asarray(jacobian(self.nx / 2, self.ny / 2), np.float32)
        self.basis_k = {fft: psf_basis_kspace(basis, middle, fft) for _, fft in STAMPS}
        self._basis_k_ri = {
            fft: jnp.stack([bk.real, bk.imag], axis=-1)
            for fft, bk in self.basis_k.items()
        }

    def psf_coefficients(self, x: np.ndarray, y: np.ndarray, distortion: np.ndarray | None = None) -> np.ndarray:
        """The PSFs at 1-based pixels ``x, y`` as coefficients on ``basis_k``, for `render_batch_psf_basis`."""
        terms = psfex_terms(self.frame, x, y, len(self.basis_flux))
        if distortion is None:  # without the images of the model's distortions, which follow its own in ``basis_k``
            return psf_basis_coefficients(self.basis_flux, terms, np.zeros((len(terms), 3)))[:, : terms.shape[1]].astype(np.float32)
        return psf_basis_coefficients(self.basis_flux, terms, distortion).astype(np.float32)

    def _render_batches(
        self,
        x: np.ndarray,
        y: np.ndarray,
        flux: np.ndarray,
        size: np.ndarray,
        sersic: tuple | None = None,
        distortion: np.ndarray | None = None,
        batch: int = 64,
        cutouts: tuple | None = None,
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        coef = self.psf_coefficients(x, y, distortion)
        ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
        dx, dy = (x - ix).astype(np.float32), (y - iy).astype(np.float32)
        flux32 = np.asarray(flux, np.float32)
        jac = (psfex_terms(self.half, x, y, 6) @ self.jac).reshape(-1, 2, 2).astype(np.float32)
        multi = sersic is not None and isinstance(sersic[0], tuple)
        if sersic is not None:
            if multi:
                sersic32 = tuple(tuple(np.asarray(v, np.float32) for v in comp) for comp in sersic)
            else:
                sersic32 = tuple(np.asarray(v, np.float32) for v in sersic)
        else:
            sersic32 = None
        for s, (side, fft) in enumerate(STAMPS):
            half = side // 2
            reaches = (ix > -half) & (ix <= self.nx + half) & (iy > -half) & (iy <= self.ny + half)
            todo = np.flatnonzero((size == s) & reaches)
            if not len(todo):
                continue
            nb = min(batch, max(batch >> (2 * s), 8 if s == 2 else 1))
            bk_ri = self._basis_k_ri[fft][: coef.shape[1]]
            for k in range(0, len(todo), nb):
                i = todo[k : k + nb]
                j = i if len(i) == nb else np.resize(i, nb)  # a fixed batch length compiles once; repeats are dropped
                if sersic32 is None:
                    s_batch = None
                elif multi:
                    s_batch = tuple(tuple(v[j] for v in comp) for comp in sersic32)
                else:
                    s_batch = tuple(v[j] for v in sersic32)
                drawn = np.asarray(
                    render_batch_psf_basis(
                        flux32[j], dx[j], dy[j], coef[j], bk_ri, s_batch, jac[j],
                        nx=side, ny=side, fft_size=fft,
                        cutouts=None if cutouts is None else (*(np.asarray(v, np.float32)[j] for v in cutouts[:3]), cutouts[3]),
                    )
                )
                yield side, i, ix[i], iy[i], drawn

    def stamps(
        self,
        x: np.ndarray,
        y: np.ndarray,
        flux: np.ndarray,
        size: np.ndarray,
        sersic: tuple | None = None,
        distortion: np.ndarray | None = None,
        batch: int = 64,
        cutouts: tuple | None = None,
    ) -> Iterator[tuple[int, tuple[slice, slice], np.ndarray]]:
        """Yield ``(object, pixels, light)`` for every object that reaches the chip, ``light`` cut to it.

        ``x, y`` are 1-based pixels and ``size`` indexes `STAMPS`. ``sersic = (hlr, n, g1, g2)`` has the
        half-light radius in arcsec and the shape in the sky frame (or a tuple of
        ``(weight, hlr, n, g1, g2)`` tuples for multi-component galaxies); None draws point sources.
        ``cutouts = (images, psfs, matrix, scale)`` draws galaxies seen by a sharper telescope instead, as in
        `cutouts.cutout_kspace`; ``flux`` then multiplies the images.
        ``distortion`` ``(N, 3)`` shears each object's PSF by ``(g1, g2)`` and grows its area by ``dT/T``."""
        nx, ny = self.nx, self.ny
        for side, i, ix_i, iy_i, drawn in self._render_batches(x, y, flux, size, sersic, distortion, batch, cutouts):
            half = side // 2
            for obj, x0, y0, light in zip(i.tolist(), (ix_i - 1 - half).tolist(), (iy_i - 1 - half).tolist(), drawn):
                xl, xh = (0 if x0 < 0 else x0), (nx if x0 + side > nx else x0 + side)
                yl, yh = (0 if y0 < 0 else y0), (ny if y0 + side > ny else y0 + side)
                yield obj, (slice(yl, yh), slice(xl, xh)), light[yl - y0 : yh - y0, xl - x0 : xh - x0]

    def add(self, canvas: np.ndarray, *objects, **options) -> None:
        """Add the light of the objects of `stamps` to ``canvas``."""
        nx, ny = self.nx, self.ny
        for side, _i, ix_i, iy_i, drawn in self._render_batches(*objects, **options):
            half = side // 2
            x0s = (ix_i - 1 - half).tolist()
            y0s = (iy_i - 1 - half).tolist()
            for x0, y0, light in zip(x0s, y0s, drawn):
                if 0 <= x0 and x0 + side <= nx and 0 <= y0 and y0 + side <= ny:
                    canvas[y0 : y0 + side, x0 : x0 + side] += light
                else:
                    xl, xh = (0 if x0 < 0 else x0), (nx if x0 + side > nx else x0 + side)
                    yl, yh = (0 if y0 < 0 else y0), (ny if y0 + side > ny else y0 + side)
                    canvas[yl:yh, xl:xh] += light[yl - y0 : yh - y0, xl - x0 : xh - x0]
