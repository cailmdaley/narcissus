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
_R_MIN = 1e-5
_R_MAX = 60.0
_LOG_R_GRID = np.linspace(np.log(_R_MIN), np.log(_R_MAX), 4000)
_MATERN_LOG_GRID = (
    (2.0 ** (1.0 - _NU) / gamma(_NU)) * np.exp(_LOG_R_GRID) ** _NU * kv(_NU, np.exp(_LOG_R_GRID))
)

_R_CUT = 36.0
_S_MAX = float(np.sqrt(_R_CUT))
_N_S = 16384
_S_GRID = np.linspace(0.0, _S_MAX, _N_S + 1)
_R_GRID = _S_GRID * _S_GRID
_MATERN_S = np.empty(_N_S + 2, dtype=np.float64)
_MATERN_S[0] = 1.0
_MATERN_S[1:_N_S] = (
    (2.0 ** (1.0 - _NU) / gamma(_NU)) * _R_GRID[1:_N_S] ** _NU * kv(_NU, _R_GRID[1:_N_S])
)
_MATERN_S[_N_S:] = 0.0
_MATERN_S_DIFF = np.empty(_N_S + 2, dtype=np.float64)
_MATERN_S_DIFF[:-1] = np.diff(_MATERN_S)
_MATERN_S_DIFF[-1] = 0.0
_INV_DS = _N_S / _S_MAX
_S_LAST = float(_N_S)


def _matern_from_r2(r2: np.ndarray) -> np.ndarray:
    """Branchless linear interpolation of `matern_5_6(sqrt(r2))` on a uniform ``r**(1/2)`` grid."""
    u = np.minimum(np.sqrt(np.sqrt(r2)) * _INV_DS, _S_LAST)
    idx = u.astype(np.intp)
    return _MATERN_S[idx] + (u - idx) * _MATERN_S_DIFF[idx]


def matern_5_6(r: np.ndarray | float) -> np.ndarray:
    """Unit-variance Matérn correlation with index 5/6, von Kármán turbulence's, at scaled radius `r`."""
    r_arr = np.asarray(r, dtype=np.float64)
    return np.where(
        r_arr <= _R_MIN,
        1.0,
        np.where(
            r_arr >= _R_MAX,
            0.0,
            np.interp(np.log(np.maximum(r_arr, _R_MIN)), _LOG_R_GRID, _MATERN_LOG_GRID),
        ),
    )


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


def _chip_polynomials(x1, y1, nx: int | None = None, ny: int | None = None) -> np.ndarray:
    """The six polynomials of total degree <= 2, orthonormal over a chip, at 1-based pixels: ``(N, 6)``."""
    from tael import psfex_reg

    if (nx is None or nx == int(psfex_reg.CCD_NX)) and (ny is None or ny == int(psfex_reg.CCD_NY)):
        u, v = psfex_reg.ccd_coordinates(np.column_stack([x1, y1]))
    else:
        nx = int(psfex_reg.CCD_NX) if nx is None else nx
        ny = int(psfex_reg.CCD_NY) if ny is None else ny
        u = 2.0 * (np.asarray(x1, float) - 1.0) / (nx - 1.0) - 1.0
        v = 2.0 * (np.asarray(y1, float) - 1.0) / (ny - 1.0) - 1.0
    return psfex_reg.ortho_design(u, v)


def _projection_nodes() -> tuple[np.ndarray, np.ndarray]:
    from tael import psfex_reg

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
        self.poly = _chip_polynomials(x1, y1)


def _matern(a: np.ndarray, b: np.ndarray, length: float) -> np.ndarray:
    a2 = np.sum(a * a, axis=1)[:, None]
    b2 = np.sum(b * b, axis=1)[None, :]
    d2 = np.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0)
    return _matern_from_r2(d2 * (1.0 / (length * length)))


def _matern_matvec(a: np.ndarray, b: np.ndarray, w: np.ndarray, length: float, *, chunk: int = 512) -> np.ndarray:
    """Compute ``_matern(a, b, length) @ w`` in row chunks to stay cache-resident."""
    n = len(a)
    if len(b) == 0:
        return np.zeros((n, w.shape[1]), dtype=np.float64)
    out = np.empty((n, w.shape[1]), dtype=np.float64)
    b2 = np.sum(b * b, axis=1)[None, :]
    b_t = b.T
    inv_l2 = 1.0 / (length * length)
    for s in range(0, n, chunk):
        ac = a[s : s + chunk]
        d2 = np.maximum(np.sum(ac * ac, axis=1)[:, None] + b2 - 2.0 * (ac @ b_t), 0.0)
        out[s : s + chunk] = _matern_from_r2(d2 * inv_l2) @ w
    return out


def _cheb_interp_matrix(t_target: np.ndarray, n_cheb: int) -> tuple[np.ndarray, np.ndarray]:
    """1D Chebyshev extrema nodes on ``[-1, 1]`` and exact interpolation matrix onto ``t_target``."""
    nodes = np.cos(np.pi * np.arange(n_cheb, dtype=np.float64) / (n_cheb - 1))
    deg = n_cheb - 1
    v_nodes = np.polynomial.chebyshev.chebvander(nodes, deg)
    v_target = np.polynomial.chebyshev.chebvander(t_target, deg)
    return nodes, np.linalg.solve(v_nodes.T, v_target.T).T


def _unit_covariances(
    a: _Points, b: _Points, chip_uv, length: float, *, proj_uv: dict | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Covariance between points of the projected unit-variance Matérn field, and of the
    unit-variance chip polynomials."""
    nx1, ny1 = _projection_nodes()
    n_proj = len(nx1)
    q = _chip_polynomials(nx1, ny1) / n_proj  # node weights of each polynomial's coefficient
    ca, cb = np.unique(a.ccd), np.unique(b.ccd)
    na, nb = len(ca), len(cb)
    node_a = np.concatenate(
        [proj_uv[int(c)] if proj_uv is not None and int(c) in proj_uv else chip_uv[int(c)](nx1, ny1) for c in ca],
        axis=0,
    )
    node_b = np.concatenate(
        [proj_uv[int(c)] if proj_uv is not None and int(c) in proj_uv else chip_uv[int(c)](nx1, ny1) for c in cb],
        axis=0,
    )
    out = _matern(a.uv, b.uv, length)
    poly = np.zeros_like(out)

    coef_a_b = np.matmul(
        q.T[None, :, :], _matern(node_a, b.uv, length).reshape(na, n_proj, len(b.uv))
    )  # (na, 6, N_b)
    a_coef_b = np.matmul(
        _matern(a.uv, node_b, length).reshape(len(a.uv), nb, n_proj), q
    )  # (N_a, nb, 6)
    k_nq = np.matmul(_matern(node_a, node_b, length).reshape(na * n_proj, nb, n_proj), q).reshape(na, n_proj, nb * 6)
    cc_all = np.matmul(q.T[None, :, :], k_nq).reshape(na, 6, nb * 6)

    tmp_a = np.empty((len(a.uv), nb, 6), dtype=np.float64)
    masks_a = {}
    for d_i, d in enumerate(ca):
        m = a.ccd == d
        masks_a[int(d)] = m
        out[m] -= a.poly[m] @ coef_a_b[d_i]
        tmp_a[m] = (a.poly[m] @ cc_all[d_i]).reshape(-1, nb, 6)
    for c_i, c in enumerate(cb):
        m = b.ccd == c
        bp_t = b.poly[m].T
        out[:, m] += (tmp_a[:, c_i, :] - a_coef_b[:, c_i, :]) @ bp_t
        if int(c) in masks_a:
            ma = masks_a[int(c)]
            poly[np.ix_(ma, m)] = a.poly[ma] @ bp_t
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
    nx1, ny1 = _projection_nodes()
    proj_uv = {c: e["chip_uv"][c](nx1, ny1) for c in np.unique(pts.ccd)}
    d = e["d"] - e["d"].mean(axis=0)
    iu = np.triu_indices(len(d), 1)
    which = np.digitize(np.hypot(*(pts.uv[iu[0]] - pts.uv[iu[1]]).T), bins) - 1
    ok = which < nb
    pair_sum = lambda m: np.bincount(which[ok], m[iu][ok], minlength=nb)
    unit, diag = np.zeros((len(lengths), 2, nb)), np.zeros(len(lengths))
    for j, length in enumerate(lengths):
        covs = _unit_covariances(pts, pts, e["chip_uv"], length, proj_uv=proj_uv)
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
    project_poly: bool = True,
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
    project_poly : bool
        When ``True``, project degree-2 chip polynomials out of the Matérn field and draw
        independent polynomial fit noise ``poly_var`` per CCD (appropriate for per-CCD PSFEx).
        When ``False``, draw and condition the unprojected focal-plane Matérn field directly
        (appropriate for cross-CCD models such as ``PixelPsfField``).

    Returns
    -------
    dict
        ``{ccd: (3, ny, nx)}`` on the grids of `star_residuals.interp_grid`.
    """
    from tael import psfex_reg

    from .star_residuals import interp_grid

    rng = np.random.default_rng(seed)
    ccds = sorted(chip_uv)
    nx, ny = int(psfex_reg.CCD_NX) // step + 1, int(psfex_reg.CCD_NY) // step + 1
    xg = psfex_reg.XC + psfex_reg.LX * np.linspace(-1.0, 1.0, nx)
    yg = psfex_reg.YC + psfex_reg.LY * np.linspace(-1.0, 1.0, ny)
    X, Y = (a.ravel() for a in np.meshgrid(xg, yg))
    basis = _chip_polynomials(X, Y) if project_poly else None
    trapz = (
        np.outer(*(np.r_[0.5, np.ones(n - 2), 0.5] / (n - 1) for n in (ny, nx))).ravel()
        if project_poly
        else None
    )
    node_uv = {c: chip_uv[c](X, Y) for c in ccds}
    all_uv = np.concatenate(list(node_uv.values()))
    lo = all_uv.min(0) - 1.0
    span = all_uv.max(0) - lo + 1.0
    shape = tuple(int(np.ceil((span[k] + 6 * max(p.length for p in priors)) / _FFT_STEP)) for k in (1, 0))

    n_star = len(stars["ccd"])
    pts = _Points(stars["x1"], stars["y1"], stars["ccd"], chip_uv) if n_star else None
    if project_poly and n_star:
        nx1, ny1 = _projection_nodes()
        q_proj = _chip_polynomials(nx1, ny1) / len(nx1)
        proj_uv = {c: chip_uv[c](nx1, ny1) for c in ccds}
    else:
        q_proj = None
        proj_uv = {}
    star_ccds = np.unique(stars["ccd"]) if n_star else np.empty(0, int)
    star_masks = {int(c): stars["ccd"] == c for c in star_ccds}
    node_b_all = (
        np.concatenate([proj_uv[int(c)] for c in star_ccds], axis=0)
        if (project_poly and n_star)
        else None
    )
    chip_bbox = {c: (node_uv[c].min(0), node_uv[c].max(0)) for c in ccds} if n_star else {}

    ncx, ncy = 9, 17
    use_cheb_grid = bool(n_star and nx * ny > 2 * ncx * ncy)
    if use_cheb_grid:
        tx_nodes, mx_cheb = _cheb_interp_matrix(np.linspace(-1.0, 1.0, nx), ncx)
        ty_nodes, my_cheb = _cheb_interp_matrix(np.linspace(-1.0, 1.0, ny), ncy)
        cx_px = psfex_reg.XC + psfex_reg.LX * tx_nodes
        cy_px = psfex_reg.YC + psfex_reg.LY * ty_nodes
        cx_grid, cy_grid = (a.ravel() for a in np.meshgrid(cx_px, cy_px))
        cheb_uv = {c: chip_uv[c](cx_grid, cy_grid) for c in ccds}
    else:
        mx_cheb = my_cheb = None
        cheb_uv = {}

    mean = static or {c: np.zeros((3, 2, 2)) for c in ccds}
    out = {c: np.empty((3, ny, nx)) for c in ccds}
    for cols, prior in (([0, 1], priors[0]), ([2], priors[1])):
        field = _matern_field(shape, prior.length, len(cols), rng) * np.sqrt(prior.var)
        for c in ccds:
            at = (node_uv[c] - lo).T[::-1] / _FFT_STEP
            f = np.stack([map_coordinates(g, at, order=1) for g in field])
            if project_poly:
                coef = np.sqrt(prior.poly_var) * rng.standard_normal((len(cols), 6)) - (f * trapz) @ basis
                out[c][cols] = (f + coef @ basis.T).reshape(len(cols), ny, nx)
            else:
                out[c][cols] = f.reshape(len(cols), ny, nx)
        if n_star:
            var = prior.star_variance(stars["snr"])
            miss = stars["d"][:, cols] - rng.standard_normal((n_star, len(cols))) * np.sqrt(var)[:, None]
            for c, m in star_masks.items():
                x1, y1 = stars["x1"][m], stars["y1"][m]
                miss[m] -= (interp_grid(out[c], x1, y1) + interp_grid(mean[c], x1, y1))[:, cols]
            if project_poly:
                k, poly = _unit_covariances(pts, pts, chip_uv, prior.length, proj_uv=proj_uv)
                k = prior.var * k + prior.poly_var * poly + np.diag(var)
                weights = cho_solve(cho_factor(k, lower=True), miss)
                v_by_ccd = {c: pts.poly[m].T @ weights[m] for c, m in star_masks.items()}
                u_all = np.concatenate([q_proj @ v_by_ccd[int(c)] for c in star_ccds], axis=0)
                src_uv = np.vstack([pts.uv, node_b_all])
                src_w = np.vstack([weights, -u_all])
            else:
                k = prior.var * _matern(pts.uv, pts.uv, prior.length) + np.diag(var)
                weights = cho_solve(cho_factor(k, lower=True), miss)
                v_by_ccd = {}
                src_uv = pts.uv
                src_w = weights
            cut = _R_CUT * prior.length
            do_cheb = use_cheb_grid and prior.length >= 1.5
            pad = 2.5
            for c in ccds:
                bmin, bmax = chip_bbox[c]
                in_cut = (
                    (src_uv[:, 0] >= bmin[0] - cut)
                    & (src_uv[:, 0] <= bmax[0] + cut)
                    & (src_uv[:, 1] >= bmin[1] - cut)
                    & (src_uv[:, 1] <= bmax[1] + cut)
                )
                if do_cheb:
                    in_near = (
                        (src_uv[:, 0] >= bmin[0] - pad)
                        & (src_uv[:, 0] <= bmax[0] + pad)
                        & (src_uv[:, 1] >= bmin[1] - pad)
                        & (src_uv[:, 1] <= bmax[1] + pad)
                    )
                    near = in_cut & in_near
                    far = in_cut & (~in_near)
                    kv = _matern_matvec(node_uv[c], src_uv[near], src_w[near], prior.length)
                    if np.any(far):
                        kv_c = _matern_matvec(cheb_uv[c], src_uv[far], src_w[far], prior.length)
                        kv = kv + np.einsum(
                            "ya,xb,abk->yxk", my_cheb, mx_cheb, kv_c.reshape(ncy, ncx, len(cols))
                        ).reshape(ny * nx, len(cols))
                else:
                    kv = _matern_matvec(node_uv[c], src_uv[in_cut], src_w[in_cut], prior.length)
                if project_poly:
                    kv_proj = q_proj.T @ _matern_matvec(proj_uv[c], src_uv[in_cut], src_w[in_cut], prior.length)
                    delta = prior.var * (kv - basis @ kv_proj)
                    if c in v_by_ccd:
                        delta = delta + prior.poly_var * (basis @ v_by_ccd[c])
                else:
                    delta = prior.var * kv
                out[c][cols] += delta.T.reshape(len(cols), ny, nx)
    for c in ccds:
        out[c] += interp_grid(mean[c], X, Y).T.reshape(3, ny, nx)
    return out
