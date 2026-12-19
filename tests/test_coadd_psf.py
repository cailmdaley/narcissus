"""Unit tests for `narcissus.images.coaddition.coadd_psf_stamps`."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images import coadd_psf_stamps

pytestmark = pytest.mark.decision("images_and_psf.coadd_resampling")


def _unweighted_moments(stamp: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return `(cx, cy, T, g1, g2)` in pixel units from a 2D unit-sum stamp."""
    ny, nx = stamp.shape
    x = np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)
    y = np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)
    xx, yy = np.meshgrid(x, y)
    w = stamp / float(np.sum(stamp))
    cx = float(np.sum(w * xx))
    cy = float(np.sum(w * yy))
    dx = xx - cx
    dy = yy - cy
    mxx = float(np.sum(w * dx * dx))
    myy = float(np.sum(w * dy * dy))
    mxy = float(np.sum(w * dx * dy))
    t = mxx + myy
    det = max(mxx * myy - mxy * mxy, 0.0)
    denom = t + 2.0 * np.sqrt(det)
    return cx, cy, t, (mxx - myy) / denom, 2.0 * mxy / denom


def _gaussian_cov(sigma: float, g1: float, g2: float) -> np.ndarray:
    """Covariance matrix of a 2D Gaussian with det(Sigma) = sigma^4 and shear (g1, g2)."""
    g2_norm = g1 * g1 + g2 * g2
    s_mat = np.array([[1.0 + g1, g2], [g2, 1.0 - g1]], dtype=np.float64) / np.sqrt(1.0 - g2_norm)
    return (sigma * sigma) * (s_mat @ s_mat)


def _numpy_lanczos3_shift(stamp: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Independent separable Lanczos-3 shift by `(+dx, +dy)` pixels in pure NumPy."""
    ny, nx = stamp.shape
    a = 3

    def _kernel_1d(n: int, d: float) -> np.ndarray:
        i = np.arange(n, dtype=np.float64)[:, None]
        j = np.arange(n, dtype=np.float64)[None, :]
        u = i - d - j
        k = np.where(np.abs(u) < a, np.sinc(u) * np.sinc(u / a), 0.0)
        return k

    kx = _kernel_1d(nx, dx)
    ky = _kernel_1d(ny, dy)
    return ky @ stamp @ kx.T


def test_coadd_psf_stamps_matches_analytic_gaussian_mixture_and_dropouts():
    galsim = pytest.importorskip("galsim")

    sigmas = [2.2, 2.6, 3.0, 3.4, 2.8]
    g1s = [0.06, -0.04, 0.02, -0.05, 0.03]
    g2s = [-0.03, 0.05, -0.02, 0.04, -0.01]
    weights = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    n = 65

    stamps = []
    covs = []
    for sig, g1, g2 in zip(sigmas, g1s, g2s):
        im = galsim.Gaussian(sigma=sig).shear(g1=g1, g2=g2).drawImage(
            nx=n, ny=n, scale=1.0, method="no_pixel"
        ).array
        stamps.append(im / float(im.sum()))
        covs.append(_gaussian_cov(sig, g1, g2))

    # Full 5-exposure weighted combination matches exact analytic mixture covariance.
    coadd = coadd_psf_stamps(stamps, weights)
    assert np.isclose(coadd.sum(), 1.0, atol=1e-13)
    cx, cy, t, g1, g2 = _unweighted_moments(coadd)
    cov_true = sum(w * c for w, c in zip(weights, covs))
    t_true = float(cov_true[0, 0] + cov_true[1, 1])
    det_true = float(np.linalg.det(cov_true))
    denom_true = t_true + 2.0 * np.sqrt(det_true)
    g1_true = float((cov_true[0, 0] - cov_true[1, 1]) / denom_true)
    g2_true = float(2.0 * cov_true[0, 1] / denom_true)
    assert abs(cx) < 1e-12 and abs(cy) < 1e-12
    assert abs(t - t_true) < 1e-5
    assert abs(g1 - g1_true) < 1e-5 and abs(g2 - g2_true) < 1e-5

    # An exposure that does not cover the position has weight 0; the rest renormalise.
    coadd_drop = coadd_psf_stamps(stamps, np.r_[0.0, weights[1:]])
    w_drop = weights[1:] / weights[1:].sum()
    cov_drop = sum(w * c for w, c in zip(w_drop, covs[1:]))
    _, _, t_d, g1_d, g2_d = _unweighted_moments(coadd_drop)
    t_drop_true = float(cov_drop[0, 0] + cov_drop[1, 1])
    denom_d = t_drop_true + 2.0 * np.sqrt(float(np.linalg.det(cov_drop)))
    assert abs(t_d - t_drop_true) < 1e-5
    assert abs(g1_d - (cov_drop[0, 0] - cov_drop[1, 1]) / denom_d) < 1e-5
    assert abs(g2_d - 2.0 * cov_drop[0, 1] / denom_d) < 1e-5


def test_coadd_psf_stamps_shift_convention_quadrupole_and_lanczos3_parity():
    galsim = pytest.importorskip("galsim")

    n = 65
    sig = 2.5
    base = galsim.Gaussian(sigma=sig).drawImage(nx=n, ny=n, scale=1.0, method="no_pixel").array
    base /= float(base.sum())

    # Positive shift (+0.35, -0.25): lanczos15 recovers exact HSM centroid; lanczos3 matches pure-NumPy Lanczos-3.
    dx, dy = 0.35, -0.25
    cen = 0.5 * (n + 1)
    shifted_l15 = coadd_psf_stamps(
        [base], np.array([1.0]), shifts_px=np.array([[dx, dy]]), interpolant="lanczos15"
    )
    res_l15 = galsim.hsm.FindAdaptiveMom(galsim.Image(shifted_l15, scale=1.0))
    assert abs((res_l15.moments_centroid.x - cen) - dx) < 1e-4
    assert abs((res_l15.moments_centroid.y - cen) - dy) < 1e-4

    shifted = coadd_psf_stamps(
        [base], np.array([1.0]), shifts_px=np.array([[dx, dy]]), interpolant="lanczos3"
    )
    ref_np = _numpy_lanczos3_shift(base, dx, dy)
    ref_np /= float(ref_np.sum())
    max_rel = float(np.max(np.abs(shifted - ref_np)) / np.max(ref_np))
    assert max_rel < 2e-5
    # Both unweighted and HSM centroids match the pure-NumPy Lanczos-3 kernel identically.
    cx, cy, _, _, _ = _unweighted_moments(shifted)
    cx_ref, cy_ref, _, _, _ = _unweighted_moments(ref_np)
    assert abs(cx - cx_ref) < 1e-6 and abs(cy - cy_ref) < 1e-6
    res_l3 = galsim.hsm.FindAdaptiveMom(galsim.Image(shifted, scale=1.0))
    res_np = galsim.hsm.FindAdaptiveMom(galsim.Image(ref_np, scale=1.0))
    assert abs(res_l3.moments_centroid.x - res_np.moments_centroid.x) < 1e-5
    assert abs(res_l3.moments_centroid.y - res_np.moments_centroid.y) < 1e-5

    # Symmetric +/- 0.4 px astrometric offsets along x induce exact quadrupole broadening +e1.
    shifts = np.array([[+0.4, 0.0], [-0.4, 0.0]])
    coadd_jitter = coadd_psf_stamps([base, base], np.array([0.5, 0.5]), shifts_px=shifts, interpolant="lanczos15")
    cx_j, cy_j, t_j, g1_j, g2_j = _unweighted_moments(coadd_jitter)
    # Analytic: M_xx = sig^2 + 0.4^2, M_yy = sig^2
    mxx_exp = sig * sig + 0.16
    myy_exp = sig * sig
    t_exp = mxx_exp + myy_exp
    g1_exp = (mxx_exp - myy_exp) / (t_exp + 2.0 * np.sqrt(mxx_exp * myy_exp))
    assert abs(cx_j) < 1e-6 and abs(cy_j) < 1e-6
    assert abs(t_j / t_exp - 1.0) < 5e-4
    assert abs(g1_j - g1_exp) < 2e-4
    assert abs(g2_j) < 1e-6
