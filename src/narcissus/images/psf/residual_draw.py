"""Random draws of the error of a chip-wise PSF model, conditional on an exposure's stars.

A PSF model fitted chip by chip as a low-order polynomial misses two things: structure smaller than
a chip (mostly the atmosphere's), and its own fit noise. Both are described here as Gaussian fields
over the focal plane, for the ellipticity error ``(de1, de2)`` and the size error ``dT/T`` (star
minus model, in the chip's pixel frame):

    error = static chip pattern + (1 - P) Matérn-5/6 field + chip polynomial noise + star noise

``P`` projects onto the chip's polynomials (total degree 2), which the fit has already absorbed.
`fit_residual_prior` finds the amplitudes and correlation length from held-out stars;
`draw_residual_grids` draws one realization per exposure that agrees with that exposure's held-out
stars within their noise and has the prior's small-scale power everywhere else. A posterior mean
lacks that power between the stars.

A draw is evaluated anywhere with `star_residuals.interp_grid`. Not differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import map_coordinates
from scipy.optimize import nnls
from scipy.special import gamma, kv

_PROJ_X, _PROJ_Y = 6, 13  # nodes per chip on which the polynomial projection is integrated
_FFT_STEP = 0.15  # arcmin

_NU = 5.0 / 6.0
_LOG_R_GRID = np.linspace(np.log(1e-5), np.log(60.0), 4000)
_MATERN_GRID = (
    (2.0 ** (1.0 - _NU) / gamma(_NU)) * np.exp(_LOG_R_GRID) ** _NU * kv(_NU, np.exp(_LOG_R_GRID))
)


def matern_5_6(r: np.ndarray | float) -> np.ndarray:
    """Unit-variance Matérn correlation with index 5/6, von Kármán turbulence's, at scaled radius `r`."""
    r_arr = np.asarray(r, dtype=np.float64)
    out = np.interp(np.log(np.maximum(r_arr, 1e-5)), _LOG_R_GRID, _MATERN_GRID, right=0.0)
    return np.where(r_arr <= 1e-5, 1.0, out)


@dataclass(frozen=True)
class ResidualPrior:
    """Amplitudes of the model error for one quantity (one ellipticity component, or ``dT/T``).

    ``var`` and ``length`` [arcmin] belong to the Matérn-5/6 field before the chip polynomial is
    projected out; ``poly_var`` is the variance of each of the six orthonormal chip polynomials;
    the noise variance of a star is ``noise0 + noise_snr / snr**2``."""

    var: float
    length: float
    poly_var: float
    noise0: float
    noise_snr: float

    def star_variance(self, snr) -> np.ndarray:
        return self.noise0 + self.noise_snr / np.maximum(np.asarray(snr, float), 1.0) ** 2


def chip_polynomials(x1, y1, nx: int | None = None, ny: int | None = None) -> np.ndarray:
    """The six polynomials of total degree <= 2, orthonormal over a chip, at 1-based pixels: ``(N, 6)``."""
    from shapepipe.modules.psfex_reg_package import psfex_reg

    if (nx is None or nx == int(psfex_reg.CCD_NX)) and (ny is None or ny == int(psfex_reg.CCD_NY)):
        u, v = psfex_reg.ccd_coordinates(np.column_stack([x1, y1]))
    else:
        nx = int(psfex_reg.CCD_NX) if nx is None else nx
        ny = int(psfex_reg.CCD_NY) if ny is None else ny
        u = 2.0 * (np.asarray(x1, float) - 1.0) / (nx - 1.0) - 1.0
        v = 2.0 * (np.asarray(y1, float) - 1.0) / (ny - 1.0) - 1.0
    return psfex_reg.ortho_design(u, v)


def _projection_nodes() -> tuple[np.ndarray, np.ndarray]:
    from shapepipe.modules.psfex_reg_package import psfex_reg

    x = psfex_reg.XC + psfex_reg.LX * (2.0 * (np.arange(_PROJ_X) + 0.5) / _PROJ_X - 1.0)
    y = psfex_reg.YC + psfex_reg.LY * (2.0 * (np.arange(_PROJ_Y) + 0.5) / _PROJ_Y - 1.0)
    X, Y = np.meshgrid(x, y)
    return X.ravel(), Y.ravel()


class _Points:
    """Points on the chips of one exposure, with what projecting a field at them needs."""

    def __init__(self, x1, y1, ccd, chip_uv):
        self.ccd = np.asarray(ccd)
        self.uv = np.empty((len(self.ccd), 2))
        for c in np.unique(self.ccd):
            m = self.ccd == c
            self.uv[m] = chip_uv[c](np.asarray(x1)[m], np.asarray(y1)[m])
        self.poly = chip_polynomials(x1, y1)


def _matern(a: np.ndarray, b: np.ndarray, length: float) -> np.ndarray:
    d2 = (a[:, None, 0] - b[None, :, 0]) ** 2 + (a[:, None, 1] - b[None, :, 1]) ** 2
    return matern_5_6(np.sqrt(d2) / length)


def _unit_covariances(a: _Points, b: _Points, chip_uv, length: float) -> tuple[np.ndarray, np.ndarray]:
    """Covariance between points of the projected unit-variance Matérn field, and of the
    unit-variance chip polynomials."""
    nx1, ny1 = _projection_nodes()
    q = chip_polynomials(nx1, ny1) / len(nx1)  # node weights of each polynomial's coefficient
    ca, cb = np.unique(a.ccd), np.unique(b.ccd)
    node_a = {c: chip_uv[c](nx1, ny1) for c in ca}
    node_b = {c: chip_uv[c](nx1, ny1) for c in cb}
    k = _matern(a.uv, b.uv, length)
    poly = np.zeros_like(k)
    coef_a_b = {c: q.T @ _matern(node_a[c], b.uv, length) for c in ca}  # <coefficient, field at b>
    a_coef_b = {c: _matern(a.uv, node_b[c], length) @ q for c in cb}
    out = k.copy()
    for c in ca:
        m = a.ccd == c
        out[m] -= a.poly[m] @ coef_a_b[c]
    for c in cb:
        m = b.ccd == c
        out[:, m] -= a_coef_b[c] @ b.poly[m].T
        for d in ca:
            n = a.ccd == d
            cc = q.T @ _matern(node_a[d], node_b[c], length) @ q
            out[np.ix_(n, m)] += a.poly[n] @ cc @ b.poly[m].T
            if c == d:
                poly[np.ix_(n, m)] = a.poly[n] @ b.poly[m].T
    return out, poly


LENGTHS = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0)  # arcmin
BINS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)  # arcmin


def residual_pairs(exposure: dict, *, lengths=LENGTHS, bins=BINS) -> dict:
    """Sums over one exposure's star pairs that `fit_residual_prior` combines.

    ``exposure`` holds the stars' 1-based ``x1, y1``, ``ccd``, ``snr``, residuals ``d`` of shape
    ``(N, K)`` (K components sharing one prior, static pattern subtracted) and ``chip_uv``. The
    exposure mean is removed from the data and from the model covariances alike."""
    e = exposure
    nb = len(bins) - 1
    pts = _Points(e["x1"], e["y1"], e["ccd"], e["chip_uv"])
    d = e["d"] - e["d"].mean(axis=0)
    iu = np.triu_indices(len(d), 1)
    which = np.digitize(np.hypot(*(pts.uv[iu[0]] - pts.uv[iu[1]]).T), bins) - 1
    ok = which < nb
    pair_sum = lambda m: np.bincount(which[ok], m[iu][ok], minlength=nb)
    unit, diag = np.zeros((len(lengths), 2, nb)), np.zeros(len(lengths))
    for j, length in enumerate(lengths):
        covs = _unit_covariances(pts, pts, e["chip_uv"], length)
        diag[j] = np.diag(covs[0]).mean()
        for t, k in enumerate(covs):
            unit[j, t] = pair_sum(k - k.mean(0) - k.mean(1)[:, None] + k.mean())
    return dict(count=pair_sum(np.ones((len(d), len(d)))), data=pair_sum(d @ d.T / d.shape[1]), unit=unit, diag=diag,
                snr=e["snr"], d=d, lengths=lengths, bins=bins)


def fit_residual_prior(pairs: list[dict]) -> tuple[ResidualPrior, dict]:
    """Fit one `ResidualPrior` to the `residual_pairs` of many exposures.

    For every trial length the field and polynomial variances follow by non-negative least squares
    on the binned pair covariance, with errors from the scatter between exposures; the star noise
    follows from the single-star variance against S/N. Returns the prior and the binned curves."""
    lengths, bins = pairs[0]["lengths"], np.asarray(pairs[0]["bins"], float)
    counts = np.stack([p["count"] for p in pairs])
    sums = np.stack([p["data"] for p in pairs])
    w = counts.sum(0)
    data = sums.sum(0) / w
    err = np.sqrt(((sums - counts * data) ** 2).sum(0)) / w
    unit = sum(p["unit"] for p in pairs) / w
    fits = []
    for j in range(len(lengths)):
        amp, _ = nnls((unit[j] / err).T, data / err)
        fits.append((float(np.sum(((amp @ unit[j] - data) / err) ** 2)), j, amp))
    chi2, j, amp = min(fits, key=lambda f: f[0])
    var, length, poly_var = float(amp[0]), float(lengths[j]), float(amp[1])
    zero_lag = var * float(np.mean([p["diag"][j] for p in pairs])) + 6 * poly_var
    snr = np.concatenate([p["snr"] for p in pairs])
    d2 = np.concatenate([(p["d"] ** 2).mean(1) for p in pairs])
    s = np.clip(np.digitize(snr, np.quantile(snr, np.linspace(0, 1, 13))[1:-1]), 0, 11)
    median_ratio = 1.4826**-2 if pairs[0]["d"].shape[1] == 1 else np.log(2.0)  # median over mean, 1 or 2 components
    v = np.array([np.median(d2[s == k]) for k in range(12)]) / median_ratio
    inv = np.array([np.mean(1.0 / snr[s == k] ** 2) for k in range(12)])
    noise, _ = nnls(np.stack([np.ones(12), inv], 1) / v[:, None], np.maximum(v - zero_lag, 0.0) / v)
    prior = ResidualPrior(var, length, poly_var, float(noise[0]), float(noise[1]))
    return prior, dict(bins=bins, data=data, err=err, model=amp @ unit[j], field=amp[0] * unit[j, 0],
                       poly=amp[1] * unit[j, 1], chi2_by_length=[(lengths[k], c) for c, k, _ in sorted(fits, key=lambda f: f[1])],
                       zero_lag=zero_lag)


def _matern_field(shape: tuple[int, int], length: float, n: int, rng) -> np.ndarray:
    """``n`` unit-variance Matérn-5/6 fields on a periodic grid of spacing ``_FFT_STEP`` arcmin."""
    iy, ix = (np.minimum(np.arange(s), s - np.arange(s)) * _FFT_STEP for s in shape)
    power = np.maximum(np.fft.rfft2(matern_5_6(np.hypot(iy[:, None], ix[None]) / length)).real, 0.0)
    white = np.fft.rfft2(rng.standard_normal((n, *shape)))
    return np.fft.irfft2(white * np.sqrt(power), s=shape)


def draw_residual_grids(
    stars: dict,
    chip_uv: dict,
    priors: tuple[ResidualPrior, ResidualPrior],
    *,
    static: dict | None = None,
    seed,
    step: int = 64,
) -> dict[int, np.ndarray]:
    """One draw of the PSF model's error over an exposure, conditional on its stars.

    Parameters
    ----------
    stars : dict
        ``x1, y1`` (1-based pixels), ``ccd``, ``snr`` and residuals ``d`` ``(N, 3)`` =
        ``(de1, de2, dT/T)``. With no stars the draw follows the prior alone.
    chip_uv : dict
        For every chip to draw, a function from 1-based pixels ``(x1, y1)`` to focal-plane
        coordinates ``(N, 2)`` in arcmin, on one tangent plane.
    priors : (ResidualPrior, ResidualPrior)
        For each ellipticity component, and for ``dT/T``.
    static : dict, optional
        Pattern common to all exposures, ``{ccd: (3, ny, nx)}`` (`star_residuals.static_residual_grids`).
    seed :
        Anything `numpy.random.default_rng` accepts.
    step : int
        Spacing of the returned grids in pixels.

    Returns
    -------
    dict
        ``{ccd: (3, ny, nx)}`` on the grids of `star_residuals.interp_grid`.
    """
    from shapepipe.modules.psfex_reg_package import psfex_reg

    from .star_residuals import interp_grid

    rng = np.random.default_rng(seed)
    ccds = sorted(chip_uv)
    nx, ny = int(psfex_reg.CCD_NX) // step + 1, int(psfex_reg.CCD_NY) // step + 1
    xg = psfex_reg.XC + psfex_reg.LX * np.linspace(-1.0, 1.0, nx)
    yg = psfex_reg.YC + psfex_reg.LY * np.linspace(-1.0, 1.0, ny)
    X, Y = (a.ravel() for a in np.meshgrid(xg, yg))
    basis = chip_polynomials(X, Y)
    trapz = np.outer(*(np.r_[0.5, np.ones(n - 2), 0.5] / (n - 1) for n in (ny, nx))).ravel()
    node_uv = {c: chip_uv[c](X, Y) for c in ccds}
    all_uv = np.concatenate(list(node_uv.values()))
    lo = all_uv.min(0) - 1.0
    span = all_uv.max(0) - lo + 1.0
    shape = tuple(int(np.ceil((span[k] + 6 * max(p.length for p in priors)) / _FFT_STEP)) for k in (1, 0))

    n_star = len(stars["ccd"])
    pts = _Points(stars["x1"], stars["y1"], stars["ccd"], chip_uv) if n_star else None
    mean = static or {c: np.zeros((3, 2, 2)) for c in ccds}
    out = {c: np.empty((3, ny, nx)) for c in ccds}
    for cols, prior in (([0, 1], priors[0]), ([2], priors[1])):
        field = _matern_field(shape, prior.length, len(cols), rng) * np.sqrt(prior.var)
        for c in ccds:
            at = (node_uv[c] - lo).T[::-1] / _FFT_STEP
            f = np.stack([map_coordinates(g, at, order=1) for g in field])
            coef = np.sqrt(prior.poly_var) * rng.standard_normal((len(cols), 6)) - (f * trapz) @ basis
            out[c][cols] = (f + coef @ basis.T).reshape(len(cols), ny, nx)
        if n_star:
            var = prior.star_variance(stars["snr"])
            miss = stars["d"][:, cols] - rng.standard_normal((n_star, len(cols))) * np.sqrt(var)[:, None]
            for c in np.unique(stars["ccd"]):
                m = stars["ccd"] == c
                x1, y1 = stars["x1"][m], stars["y1"][m]
                miss[m] -= (interp_grid(out[c], x1, y1) + interp_grid(mean[c], x1, y1))[:, cols]
            k, poly = _unit_covariances(pts, pts, chip_uv, prior.length)
            k = prior.var * k + prior.poly_var * poly + np.diag(var)
            weights = cho_solve(cho_factor(k, lower=True), miss)
            for c in ccds:
                nodes = _Points(X, Y, np.full(X.size, c), chip_uv)
                k, poly = _unit_covariances(nodes, pts, chip_uv, prior.length)
                out[c][cols] += ((prior.var * k + prior.poly_var * poly) @ weights).T.reshape(len(cols), ny, nx)
    for c in ccds:
        out[c] += interp_grid(mean[c], X, Y).T.reshape(3, ny, nx)
    return out
