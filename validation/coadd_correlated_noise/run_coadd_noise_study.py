"""Correlated coadd sky noise in UNIONS metacalibration: FusionFilter vs stock ngmix fixnoise.

Part 1: Resolves the delta-burst16 vs why-does-z-lower-the-shear contradiction on
  - CFIS r Lanczos-3 coadds (P_lowk = 1.313, rho10 = +0.1292, rho20 = -0.0547)
  - Subaru r+z Lanczos-5 coadds (COADD_NOISE["z"], P_lowk = 0.869)
  under both ShapePipe's exact FusionFilter (numba_metacal) and stock ngmix fixnoise=True,
  separating pure shear response R_gamma from UNIONS selection response R_S / R_joint.

Part 2: Quantifies Row 8 of where-we-depart-from-des-and-rubin and Cail's 0 +- 1e-3 prior
  for r+g, r+z, and r+g+z under ShapePipe's exact FusionFilter + COADD_NOISE:
  - exact COADD_NOISE match (null), unrepaired white, HSC FOV center/edge scatter,
  - Row 8 +1.5% / +5.0% / -5.0% residual non-white power excess, and 5% directional anisotropy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import galsim
import ngmix
import numpy as np
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path.home() / "Documents/work/shapepipe-frostz/src"))
from shapepipe.modules.ngmix_package import numba_metacal as nm

# UNIONS band constants (matching Run 17/18 & ShapePipe edge)
SCALE = {"r": 0.1870, "g": 0.1858, "z": 0.1858}
NOISE = {"r": 0.0077, "g": 0.0052, "z": 0.0139}
FWHM = {"r": 0.70, "g": 0.84, "z": 0.60}
PSF_E = {"r": (0.025, -0.015), "g": (-0.020, 0.025), "z": (0.015, 0.020)}
BETA_PSF = 3.0
STAMP_SIZE = 51
REACH = 8  # Exact ShapePipe COADD_NOISE_REACH
WIDE_SIZE = STAMP_SIZE + 2 * REACH  # 67
ZP_UJY = 23.9
GAMMA_TRUE = 0.02  # True applied shear (+-0.02); cancels O(gamma^2) in paired Delta m
METACAL_STEP = 0.01

# ShapePipe exact COADD_NOISE tables (exposures.py)
COADD_NOISE = {
    "z": np.array([-0.0592, 0.0449, -0.0271, 0.0107, -0.0031, 0.0010]),
    "g": np.array([-0.0519, 0.0398, -0.0229, 0.0097, -0.0022, 0.0010]),
}

MAG_BINS = [
    ("21.0-22.0", 21.0, 22.0),
    ("22.0-23.0", 22.0, 23.0),
    ("23.0-23.75", 23.0, 23.75),
    ("23.75-24.5", 23.75, 24.5),
]


def lanczos_kernel(x: np.ndarray, a: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    m = np.abs(x) < a
    xm = x[m]
    out[m] = np.sinc(xm) * np.sinc(xm / a)
    return out


def lanczos_1d_acf(a: int, scale_ratio: float, max_lag: int = 6, n_phase: int = 200) -> np.ndarray:
    phases = np.linspace(0.0, 1.0, n_phase, endpoint=False)
    lags = np.arange(0, max_lag + 1)
    m_vals = np.arange(-a - 2, int(np.ceil(max_lag * scale_ratio)) + a + 3)
    cov = np.zeros(max_lag + 1)
    for phi in phases:
        w0 = lanczos_kernel(m_vals - phi, a)
        for idx, l in enumerate(lags):
            wl = lanczos_kernel(m_vals - (l * scale_ratio + phi), a)
            cov[idx] += np.sum(w0 * wl)
    cov /= cov[0]
    return cov[1:]


def make_noise_filter(kind: str, size: int = WIDE_SIZE) -> np.ndarray:
    """Return rfft2 amplitude filter sqrt(P(kx, ky)) with unit pixel variance."""
    f = np.fft.fftfreq(size)
    fx = f[: size // 2 + 1]
    if kind == "white":
        return np.ones((size, size // 2 + 1), dtype=np.float64)

    if kind == "cfis_lanczos3":
        # Matches delta-burst16 exact 24-tile CFIS r measurement:
        # P_lowk = 1.313, rho(1,0) = +0.1292, rho(2,0) = -0.0547
        r_lags = np.array([0.1292, -0.0547, -0.0016])
        lag = np.arange(1, len(r_lags) + 1)
        p1d_y = 1.0 + 2.0 * (np.cos(2.0 * np.pi * f[:, None] * lag) @ r_lags)
        p1d_x = 1.0 + 2.0 * (np.cos(2.0 * np.pi * fx[:, None] * lag) @ r_lags)
        psd = np.maximum(p1d_y[:, None] * p1d_x[None, :], 1e-6)
        return np.sqrt(psd)

    if kind in ("subaru_z", "subaru_g"):
        band = kind[-1]
        r_lags = COADD_NOISE[band]
        lag = np.arange(1, len(r_lags) + 1)
        ay = 2.0 * (np.cos(2.0 * np.pi * f[:, None] * lag) @ r_lags)
        ax = 2.0 * (np.cos(2.0 * np.pi * fx[:, None] * lag) @ r_lags)
        psd = np.maximum(1.0 + ay[:, None] + ax[None, :], 1e-6)
        return np.sqrt(psd)

    if kind.startswith("lanczos5_"):
        # e.g. lanczos5_center (s_cam=0.1683 -> P_lowk~0.92), lanczos5_edge (s_cam=0.1590 -> P_lowk~0.83)
        s_cam = 0.1683 if kind.endswith("center") else 0.1590
        r_lags = lanczos_1d_acf(5, 0.1858 / s_cam, max_lag=6)
        lag = np.arange(1, len(r_lags) + 1)
        ay = 2.0 * (np.cos(2.0 * np.pi * f[:, None] * lag) @ r_lags)
        ax = 2.0 * (np.cos(2.0 * np.pi * fx[:, None] * lag) @ r_lags)
        psd = np.maximum(1.0 + ay[:, None] + ax[None, :], 1e-6)
        return np.sqrt(psd)

    if kind.startswith("subaru_") and ("_dP_" in kind):
        # e.g. subaru_g_dP_+0.050, subaru_z_dP_+0.015, subaru_g_dP_-0.050
        # Shift low-k power by dP while strictly preserving unit pixel variance!
        parts = kind.split("_")
        band = parts[1]
        dP = float(parts[3])
        r_lags = COADD_NOISE[band].copy()
        # Distribute dP/4 into lag-1 so P(0,0) shifts by exactly dP and rho(0,0)=1
        r_lags[0] += dP / 4.0
        lag = np.arange(1, len(r_lags) + 1)
        ay = 2.0 * (np.cos(2.0 * np.pi * f[:, None] * lag) @ r_lags)
        ax = 2.0 * (np.cos(2.0 * np.pi * fx[:, None] * lag) @ r_lags)
        psd = np.maximum(1.0 + ay[:, None] + ax[None, :], 1e-6)
        return np.sqrt(psd)

    if kind.startswith("subaru_") and kind.endswith("_aniso5"):
        # 5% directional anisotropy in x vs y at low-k, preserving unit pixel variance & isotropic P_lowk
        band = kind.split("_")[1]
        r_lags = COADD_NOISE[band].copy()
        lag = np.arange(1, len(r_lags) + 1)
        r_x = r_lags.copy()
        r_y = r_lags.copy()
        # +0.025 in x, -0.025 in y -> P_x - P_y = +0.05 at low-k
        r_x[0] += 0.0125
        r_y[0] -= 0.0125
        ay = 2.0 * (np.cos(2.0 * np.pi * f[:, None] * lag) @ r_y)
        ax = 2.0 * (np.cos(2.0 * np.pi * fx[:, None] * lag) @ r_x)
        psd = np.maximum(1.0 + ay[:, None] + ax[None, :], 1e-6)
        return np.sqrt(psd)

    raise ValueError(f"Unknown noise filter kind: {kind}")


def psf_weighted_power(filt: np.ndarray, band: str) -> float:
    """PSF-weighted effective noise power P_eff / P_white on the WIDE_SIZE grid."""
    size = filt.shape[0]
    psd = filt * filt
    f = np.fft.fftfreq(size) * 2.0 * np.pi  # rad/pix
    fx = f[: size // 2 + 1]
    sig_pix = (FWHM[band] / 2.35482) / SCALE[band]
    k2 = f[:, None] ** 2 + fx[None, :] ** 2
    # Gaussian aperture weight at PSF+galaxy scale (~1.3 * sigma_PSF)
    w = np.exp(-k2 * (1.3 * sig_pix) ** 2)
    # rfft2 multiplicity: 1 for col 0 (and Nyquist if even), 2 otherwise
    mult = np.full_like(psd, 2.0)
    mult[:, 0] = 1.0
    if size % 2 == 0:
        mult[:, -1] = 1.0
    return float(np.sum(psd * w * mult) / np.sum(w * mult))


def apply_noise_filter(white_wide: np.ndarray, filt: np.ndarray, sigma: float) -> np.ndarray:
    """Filter a (WIDE_SIZE, WIDE_SIZE) unit-white draw and crop to (STAMP_SIZE, STAMP_SIZE)."""
    out = np.fft.irfft2(np.fft.rfft2(white_wide) * filt, s=(WIDE_SIZE, WIDE_SIZE))
    return out[REACH:-REACH, REACH:-REACH] * sigma


def load_euclid_q1_sample(counts_per_bin: list[int], seed: int = 20261230) -> tuple[list[dict], dict[str, float]]:
    """Load stratified real Euclid Q1 EDF-N galaxies and true bin population weights."""
    base = Path.home() / "data/public/euclid/q1"
    m = pq.read_table(base / "edfn_mer_morph.parquet").to_pandas()
    u = pq.read_table(base / "edfn_mer_ugrizYJH.parquet", columns=["object_id", "fg", "fr", "fz"]).to_pandas()
    df = m.merge(u, on="object_id", how="left")
    df = df[(df["point_like_prob"] < 0.1)].reset_index(drop=True)

    for b in ("g", "r", "z"):
        f = df[f"f{b}"].to_numpy(dtype=float)
        df[f"mag_{b}"] = np.where(f > 0, ZP_UJY - 2.5 * np.log10(np.maximum(f, 1e-12)), 30.0)

    re_raw = df["sersic_re"].to_numpy(dtype=float)
    re_arc = re_raw * 0.1 if np.nanmedian(re_raw[np.isfinite(re_raw) & (re_raw > 0)]) > 1.5 else re_raw
    df["re_arc"] = np.where(np.isfinite(re_arc) & (re_arc > 0.05), re_arc, 0.35)
    df["n_ser"] = np.where(np.isfinite(df["sersic_n"]) & (df["sersic_n"] > 0.3), np.clip(df["sersic_n"], 0.5, 4.0), 1.0)
    df["q_ser"] = np.where(np.isfinite(df["sersic_q"]) & (df["sersic_q"] > 0.1), np.clip(df["sersic_q"], 0.15, 1.0), 0.7)
    df["pa_rad"] = np.where(np.isfinite(df["sersic_angle"]), np.deg2rad(df["sersic_angle"]), 0.0)

    # Approximate true r-band S/N of an exponential galaxy to exclude S/N < 8 ghosts
    # that never enter UNIONS (keeps 23.75-24.5 representative of real UNIONS sources).
    sig_psf_r = FWHM["r"] / 2.35482
    sig_gal = df["re_arc"].to_numpy(dtype=float) / 1.678
    area_eff_pix = 4.0 * np.pi * (sig_psf_r**2 + sig_gal**2) / (SCALE["r"] ** 2)
    snr_r_approx = df["fr"].to_numpy(dtype=float) / (NOISE["r"] * np.sqrt(area_eff_pix))
    df["snr_r_approx"] = snr_r_approx

    valid = (
        (df["mag_r"] >= 21.0) & (df["mag_r"] < 24.5) &
        (df["mag_g"] < 26.5) & (df["mag_z"] < 26.0) &
        (df["re_arc"] >= 0.08) & (df["re_arc"] <= 1.2) &
        (df["snr_r_approx"] >= 8.0)
    )
    df = df[valid].reset_index(drop=True)

    rng = np.random.default_rng(seed)
    gals = []
    pop_counts = {}
    for (bname, lo, hi), n_want in zip(MAG_BINS, counts_per_bin):
        sub = df[(df["mag_r"] >= lo) & (df["mag_r"] < hi)]
        pop_counts[bname] = len(sub)
        idx = rng.choice(len(sub), size=n_want, replace=False)
        for row in sub.iloc[idx].itertuples(index=False):
            gals.append({
                "bin": bname,
                "mag_r": float(row.mag_r),
                "fr": float(row.fr),
                "fg": float(row.fg),
                "fz": float(row.fz),
                "re": float(row.re_arc),
                "n": float(row.n_ser),
                "q": float(row.q_ser),
                "pa_rad": float(row.pa_rad),
            })
    tot = sum(pop_counts.values())
    pop_fracs = {k: v / tot for k, v in pop_counts.items()}
    return gals, pop_fracs


# Global worker state
_G_PSF_GS = {}
_G_PSF_IM = {}
_G_JMAT = {}
_G_VS = {}
_G_US = {}
_G_AREA = {}
_G_PRIOR = None
_G_FILTERS = {}


def _init_worker(filter_kinds: list[str]):
    global _G_PSF_GS, _G_PSF_IM, _G_JMAT, _G_VS, _G_US, _G_AREA, _G_PRIOR, _G_FILTERS
    half = (STAMP_SIZE - 1) / 2.0
    yy, xx = np.mgrid[0:STAMP_SIZE, 0:STAMP_SIZE]
    for b in ("r", "g", "z"):
        sc = SCALE[b]
        e1, e2 = PSF_E[b]
        psf_gs = galsim.Moffat(beta=BETA_PSF, fwhm=FWHM[b]).shear(g1=e1, g2=e2)
        im = psf_gs.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc).array.astype(np.float64)
        im /= im.sum()
        _G_PSF_GS[b] = psf_gs
        _G_PSF_IM[b] = im
        _G_JMAT[b] = np.array([[sc, 0.0], [0.0, sc]], dtype=np.float64)
        _G_VS[b] = (yy - half) * sc
        _G_US[b] = (xx - half) * sc
        _G_AREA[b] = sc * sc

    rng = np.random.default_rng(1)
    cen_prior = ngmix.priors.CenPrior(0.0, 0.0, SCALE["r"], SCALE["r"], rng=rng)
    g_prior = ngmix.priors.GPriorBA(0.25, rng=rng)
    T_prior = ngmix.priors.FlatPrior(-10.0, 1.0e6, rng=rng)
    F_prior = ngmix.priors.FlatPrior(-1.0e4, 1.0e9, rng=rng)
    _G_PRIOR = ngmix.joint_prior.PriorSimpleSep(cen_prior, g_prior, T_prior, F_prior)

    for fk in filter_kinds:
        _G_FILTERS[fk] = make_noise_filter(fk, WIDE_SIZE)


def _render_galaxy(gal: dict, bands: tuple[str, ...], pa_offset: float, g1_true: float, g2_true: float) -> dict[str, np.ndarray]:
    e_mag = (1.0 - gal["q"]) / (1.0 + gal["q"])
    pa = gal["pa_rad"] + pa_offset
    out = {}
    for b in bands:
        prof = galsim.Sersic(n=gal["n"], half_light_radius=gal["re"], flux=gal[f"f{b}"])
        if e_mag > 1e-4:
            prof = prof.shear(g1=e_mag * np.cos(2.0 * pa), g2=e_mag * np.sin(2.0 * pa))
        prof = prof.shear(g1=g1_true, g2=g2_true)
        conv = galsim.Convolve([prof, _G_PSF_GS[b]])
        out[b] = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE[b]).array.astype(np.float64)
    return out


def _fit_multiband_fusion(
    sig_ims: dict[str, np.ndarray],
    w_img: dict[str, np.ndarray],
    w_corr: dict[str, np.ndarray],
    bands: tuple[str, ...],
    img_fks: dict[str, str],
    corr_fks: dict[str, str],
    axis: int = 1,
    wt_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run ShapePipe FusionFilter + fit_gauss for noshear, p, m along axis (1 or 2).

    Returns arrays of length 3 (noshear, p, m): (g_axis, s2n, T_ratio, ok).
    """
    n_b = len(bands)
    # METACAL_TYPES order in ShapePipe: ('noshear', '1p', '1m', '2p', '2m')
    idx_types = (0, 1, 2) if axis == 1 else (0, 3, 4)

    ims_per_type = [np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64) for _ in range(3)]
    wts = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    vs = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    us = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    areas = np.empty(n_b, dtype=np.float64)
    psf_T = np.empty(n_b, dtype=np.float64)
    band_idx = np.arange(n_b, dtype=np.int64)
    flux_inits = []

    for bi, b in enumerate(bands):
        n_im = apply_noise_filter(w_img[b], _G_FILTERS[img_fks[b]], NOISE[b])
        n_co = apply_noise_filter(w_corr[b], _G_FILTERS[corr_fks[b]], NOISE[b])
        m_ims, sig_rec, nvf = nm.metacal_epoch(sig_ims[b] + n_im, n_co, _G_PSF_IM[b], _G_JMAT[b])
        for ti, mt_idx in enumerate(idx_types):
            ims_per_type[ti][bi] = m_ims[mt_idx]
        wts[bi] = 1.0 / (NOISE[b] * NOISE[b] * nvf * wt_scale)
        vs[bi] = _G_VS[b]
        us[bi] = _G_US[b]
        areas[bi] = _G_AREA[b]
        psf_T[bi] = 2.0 * sig_rec * sig_rec
        flux_inits.append(max(float(sig_ims[b].sum()), 0.1))

    # Effective PSF T for T/T_PSF cut (use r-band, index 0)
    psf_T_ref = psf_T[0]
    init = np.array([0.0, 0.0, 0.0, 0.0, 0.25] + flux_inits, dtype=np.float64)

    g_out = np.full(3, np.nan)
    s2n_out = np.full(3, np.nan)
    tr_out = np.full(3, np.nan)
    ok_out = np.zeros(3, dtype=np.int8)

    g_col = 0 if axis == 1 else 1
    for ti in range(3):
        res = nm.fit_gauss(init, ims_per_type[ti], wts, vs, us, areas, psf_T, _G_PRIOR, band=band_idx)
        if res["flags"] == 0:
            g_out[ti] = res["g"][g_col]
            s2n_out[ti] = res["s2n"]
            tr_out[ti] = res["T"] / psf_T_ref
            ok_out[ti] = 1
    return g_out, s2n_out, tr_out, ok_out


def _fit_multiband_fixnoise(
    sig_ims: dict[str, np.ndarray],
    w_img: dict[str, np.ndarray],
    w_corr: dict[str, np.ndarray],
    bands: tuple[str, ...],
    img_fks: dict[str, str],
    corr_fks: dict[str, str],
    axis: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run stock ngmix.metacal.get_all_metacal(fixnoise=True) + fit_gauss."""
    n_b = len(bands)
    types = ["noshear", "1p", "1m"] if axis == 1 else ["noshear", "2p", "2m"]
    half = (STAMP_SIZE - 1) / 2.0

    ims_per_type = [np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64) for _ in range(3)]
    wts = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    vs = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    us = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    areas = np.empty(n_b, dtype=np.float64)
    psf_T = np.empty(n_b, dtype=np.float64)
    band_idx = np.arange(n_b, dtype=np.int64)
    flux_inits = []
    rng_dummy = np.random.default_rng(7)

    for bi, b in enumerate(bands):
        n_im = apply_noise_filter(w_img[b], _G_FILTERS[img_fks[b]], NOISE[b])
        n_co = apply_noise_filter(w_corr[b], _G_FILTERS[corr_fks[b]], NOISE[b])
        jac = ngmix.DiagonalJacobian(row=half, col=half, scale=SCALE[b])
        psf_obs = ngmix.Observation(_G_PSF_IM[b], jacobian=jac)
        obs = ngmix.Observation(
            sig_ims[b] + n_im,
            weight=np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (NOISE[b] * NOISE[b])),
            noise=n_co,
            jacobian=jac,
            psf=psf_obs,
        )
        mobs = ngmix.metacal.get_all_metacal(
            obs, psf="fitgauss", fixnoise=True, use_noise_image=True, types=types, step=METACAL_STEP, rng=rng_dummy
        )
        # Reconvolution PSF sigma from ShapePipe analytic formula (matches fitgauss dilated)
        sig_psf, _ = nm.psf_sigma(_G_PSF_IM[b], _G_JMAT[b])
        sig_rec = sig_psf * (1.0 + 2.0 * METACAL_STEP)
        for ti, tname in enumerate(types):
            ims_per_type[ti][bi] = mobs[tname].image
        # fixnoise doubles pixel variance
        wts[bi] = 0.5 / (NOISE[b] * NOISE[b])
        vs[bi] = _G_VS[b]
        us[bi] = _G_US[b]
        areas[bi] = _G_AREA[b]
        psf_T[bi] = 2.0 * sig_rec * sig_rec
        flux_inits.append(max(float(sig_ims[b].sum()), 0.1))

    psf_T_ref = psf_T[0]
    init = np.array([0.0, 0.0, 0.0, 0.0, 0.25] + flux_inits, dtype=np.float64)

    g_out = np.full(3, np.nan)
    s2n_out = np.full(3, np.nan)
    tr_out = np.full(3, np.nan)
    ok_out = np.zeros(3, dtype=np.int8)

    g_col = 0 if axis == 1 else 1
    for ti in range(3):
        res = nm.fit_gauss(init, ims_per_type[ti], wts, vs, us, areas, psf_T, _G_PRIOR, band=band_idx)
        if res["flags"] == 0:
            g_out[ti] = res["g"][g_col]
            s2n_out[ti] = res["s2n"]
            tr_out[ti] = res["T"] / psf_T_ref
            ok_out[ti] = 1
    return g_out, s2n_out, tr_out, ok_out


def _worker_pair(args):
    """Evaluate one galaxy pair (2 orientations x 2 shear signs) across a list of arms."""
    pair_idx, gal, arms, seed_base = args
    rng = np.random.default_rng(seed_base + pair_idx * 97)

    # All bands needed across all arms
    all_bands = sorted({b for arm in arms for b in arm["bands"]})
    need_axis2 = any(arm.get("axis", 1) == 2 for arm in arms)

    # Draw 2 independent paired white-noise realizations (one per 90-deg orientation),
    # reused identically for +gamma and -gamma (exact linearity of expectation, 30-100x
    # variance reduction) and across all arms!
    w_img_rot = [
        {b: rng.standard_normal((WIDE_SIZE, WIDE_SIZE)) for b in all_bands}
        for _ in range(2)
    ]
    w_corr_rot = [
        {b: rng.standard_normal((WIDE_SIZE, WIDE_SIZE)) for b in all_bands}
        for _ in range(2)
    ]
    w_img_draws = [w_img_rot[0], w_img_rot[0], w_img_rot[1], w_img_rot[1]]
    w_corr_draws = [w_corr_rot[0], w_corr_rot[0], w_corr_rot[1], w_corr_rot[1]]

    # Pre-render noiseless galaxy stamps for (rot0/rot90) x (+gamma/-gamma) on axis 1 (and axis 2 if needed)
    sig_ax1 = []
    sig_ax2 = [] if need_axis2 else None
    for pa_off in (0.0, 0.5 * np.pi):
        for sgn in (+1.0, -1.0):
            sig_ax1.append(_render_galaxy(gal, tuple(all_bands), pa_off, sgn * GAMMA_TRUE, 0.0))
            if need_axis2:
                sig_ax2.append(_render_galaxy(gal, tuple(all_bands), pa_off, 0.0, sgn * GAMMA_TRUE))

    # Result per arm: shape (4, 3) for g, s2n, tr, ok
    res_pair = {}
    for arm in arms:
        aname = arm["name"]
        bands = tuple(arm["bands"])
        engine = arm["engine"]
        axis = arm.get("axis", 1)
        wt_scale = arm.get("wt_scale", 1.0)
        sig_list = sig_ax1 if axis == 1 else sig_ax2

        g_arr = np.full((4, 3), np.nan)
        s2n_arr = np.full((4, 3), np.nan)
        tr_arr = np.full((4, 3), np.nan)
        ok_arr = np.zeros((4, 3), dtype=np.int8)

        for k in range(4):
            if engine == "fusion":
                g3, s3, t3, o3 = _fit_multiband_fusion(
                    sig_list[k], w_img_draws[k], w_corr_draws[k],
                    bands, arm["img_fks"], arm["corr_fks"], axis=axis, wt_scale=wt_scale,
                )
            else:
                g3, s3, t3, o3 = _fit_multiband_fixnoise(
                    sig_list[k], w_img_draws[k], w_corr_draws[k],
                    bands, arm["img_fks"], arm["corr_fks"], axis=axis,
                )
            g_arr[k] = g3
            s2n_arr[k] = s3
            tr_arr[k] = t3
            ok_arr[k] = o3

        res_pair[aname] = (g_arr, s2n_arr, tr_arr, ok_arr)
    return pair_idx, gal["bin"], res_pair


def compute_m_estimator(
    g_arr: np.ndarray,
    s2n_arr: np.ndarray,
    tr_arr: np.ndarray,
    ok_arr: np.ndarray,
    mode: str,
    fixed_mask: np.ndarray | None = None,
) -> dict:
    """Compute m (in 1e-3), R_gamma, R_S, R_tot, pass_frac from shape (N_pairs, 4, 3) arrays.

    Index k in 0..3: (rot0 +, rot0 -, rot90 +, rot90 -).
    Index t in 0..2: (noshear, p, m).
    """
    # Select mask on (N, 4, 3)
    if mode == "nocut":
        sel = (ok_arr == 1) & np.isfinite(g_arr)
        all3 = sel[:, :, 0] & sel[:, :, 1] & sel[:, :, 2]
        sel0 = sel_p = sel_m = all3
    elif mode == "snr10_fixed":
        sel = (ok_arr == 1) & np.isfinite(g_arr)
        all3 = sel[:, :, 0] & sel[:, :, 1] & sel[:, :, 2]
        if fixed_mask is not None:
            all3 = all3 & fixed_mask
        sel0 = sel_p = sel_m = all3
    else:
        # UNIONS cuts: S/N > 10, 0.2 < T/T_PSF <= 9.0
        sel = (ok_arr == 1) & np.isfinite(g_arr) & (s2n_arr > 10.0) & (tr_arr > 0.2) & (tr_arr <= 9.0)
        sel0 = sel[:, :, 0]
        sel_p = sel[:, :, 1]
        sel_m = sel[:, :, 2]

    # Positive shear indices: k in (0, 2); negative shear indices: k in (1, 3)
    pos_idx = [0, 2]
    neg_idx = [1, 3]

    # Signal: <e>_+ - <e>_- on noshear selected
    g0_pos = g_arr[:, pos_idx, 0][sel0[:, pos_idx]]
    g0_neg = g_arr[:, neg_idx, 0][sel0[:, neg_idx]]
    if len(g0_pos) < 10 or len(g0_neg) < 10:
        return {"m": np.nan, "R_gamma": np.nan, "R_S": np.nan, "R_tot": np.nan, "pass_frac": 0.0}

    de_true = 0.5 * (np.mean(g0_pos) - np.mean(g0_neg))

    # Split R_gamma: <(g_p - g_m)/(2*step)> on noshear-selected (where p & m converged)
    both_pm = sel0 & (ok_arr[:, :, 1] == 1) & (ok_arr[:, :, 2] == 1) & np.isfinite(g_arr[:, :, 1]) & np.isfinite(g_arr[:, :, 2])
    R_gamma = float(np.mean((g_arr[:, :, 1][both_pm] - g_arr[:, :, 2][both_pm]) / (2.0 * METACAL_STEP)))

    if mode in ("nocut", "snr10_fixed"):
        R_S = 0.0
        R_tot = R_gamma
    elif mode == "unions_split":
        ok0 = (ok_arr[:, :, 0] == 1) & np.isfinite(g_arr[:, :, 0])
        gp = g_arr[:, :, 0][sel_p & ok0]
        gm = g_arr[:, :, 0][sel_m & ok0]
        R_S = float((np.mean(gp) - np.mean(gm)) / (2.0 * METACAL_STEP))
        R_tot = R_gamma + R_S
    elif mode == "unions_joint":
        gp = g_arr[:, :, 1][sel_p]
        gm = g_arr[:, :, 2][sel_m]
        R_tot = float((np.mean(gp) - np.mean(gm)) / (2.0 * METACAL_STEP))
        R_S = R_tot - R_gamma
    else:
        raise ValueError(mode)

    m_val = (de_true / (GAMMA_TRUE * R_tot) - 1.0) * 1e3
    return {
        "m": float(m_val),
        "R_gamma": float(R_gamma),
        "R_S": float(R_S),
        "R_tot": float(R_tot),
        "pass_frac": float(np.mean(sel0)),
    }


def summarize_arms(
    arm_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    bins_arr: np.ndarray,
    pop_fracs: dict[str, float],
    ref_map: dict[str, str],
    n_jk: int = 20,
) -> dict:
    """Compute binned and survey-weighted m, paired Delta m, and response-only dm_R with jackknife errors."""
    out = {}
    # Precompute fixed UNIONS selection mask on each reference arm (both +gamma and -gamma pass)
    fixed_masks = {}
    for aname, ref_name in ref_map.items():
        if ref_name is None:
            continue
        rg, rs, rt, ro = arm_data[ref_name]
        pass0 = (ro[:, :, 0] == 1) & np.isfinite(rg[:, :, 0]) & (rs[:, :, 0] > 10.0) & (rt[:, :, 0] > 0.2) & (rt[:, :, 0] <= 9.0)
        # Require both +gamma and -gamma of a given orientation to pass so shape/pixel noise cancels identically
        m_rot0 = pass0[:, 0] & pass0[:, 1]
        m_rot90 = pass0[:, 2] & pass0[:, 3]
        fmask = np.stack([m_rot0, m_rot0, m_rot90, m_rot90], axis=1)
        fixed_masks[aname] = fmask

    for mode in ("snr10_fixed", "nocut", "unions_joint"):
        out[mode] = {}
        for aname, (g, s, t, o) in arm_data.items():
            ref_name = ref_map.get(aname)
            fmask = fixed_masks.get(aname)
            arm_res = {"bins": {}, "survey": {}}

            bin_m, bin_dm, bin_dmR = {}, {}, {}
            bin_jk_m, bin_jk_dm, bin_jk_dmR = {}, {}, {}
            bin_pass = {}

            for bname, _, _ in MAG_BINS:
                bm = bins_arr == bname
                idx = np.where(bm)[0]
                fm_idx = fmask[idx] if fmask is not None else None
                est = compute_m_estimator(g[idx], s[idx], t[idx], o[idx], mode, fixed_mask=fm_idx)
                est_ref = (
                    compute_m_estimator(
                        arm_data[ref_name][0][idx],
                        arm_data[ref_name][1][idx],
                        arm_data[ref_name][2][idx],
                        arm_data[ref_name][3][idx],
                        mode,
                        fixed_mask=fm_idx,
                    )
                    if ref_name is not None
                    else None
                )

                blocks = np.array_split(idx, n_jk)
                jk_m = np.empty(n_jk)
                jk_dm = np.empty(n_jk)
                jk_dmR = np.empty(n_jk)
                for jb in range(n_jk):
                    keep = np.concatenate([blocks[k] for k in range(n_jk) if k != jb])
                    fm_k = fmask[keep] if fmask is not None else None
                    e_j = compute_m_estimator(g[keep], s[keep], t[keep], o[keep], mode, fixed_mask=fm_k)
                    jk_m[jb] = e_j["m"]
                    if ref_name is not None:
                        er_j = compute_m_estimator(
                            arm_data[ref_name][0][keep],
                            arm_data[ref_name][1][keep],
                            arm_data[ref_name][2][keep],
                            arm_data[ref_name][3][keep],
                            mode,
                            fixed_mask=fm_k,
                        )
                        jk_dm[jb] = e_j["m"] - er_j["m"]
                        jk_dmR[jb] = (er_j["R_tot"] / e_j["R_tot"] - 1.0) * 1e3
                    else:
                        jk_dm[jb] = 0.0
                        jk_dmR[jb] = 0.0

                err_m = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_m - np.mean(jk_m)) ** 2)))
                dm_val = float(est["m"] - est_ref["m"]) if est_ref is not None else 0.0
                dmR_val = float((est_ref["R_tot"] / est["R_tot"] - 1.0) * 1e3) if est_ref is not None else 0.0
                err_dm = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_dm - np.mean(jk_dm)) ** 2))) if ref_name is not None else 0.0
                err_dmR = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_dmR - np.mean(jk_dmR)) ** 2))) if ref_name is not None else 0.0

                arm_res["bins"][bname] = {
                    "m": est["m"],
                    "m_err": err_m,
                    "dm": dm_val,
                    "dm_err": err_dm,
                    "dm_R": dmR_val,
                    "dm_R_err": err_dmR,
                    "R_gamma": est["R_gamma"],
                    "R_S": est["R_S"],
                    "R_tot": est["R_tot"],
                    "pass_frac": est["pass_frac"],
                }
                bin_m[bname] = est["m"]
                bin_dm[bname] = dm_val
                bin_dmR[bname] = dmR_val
                bin_jk_m[bname] = jk_m
                bin_jk_dm[bname] = jk_dm
                bin_jk_dmR[bname] = jk_dmR
                bin_pass[bname] = est["pass_frac"]

            w_raw = {b: pop_fracs[b] * max(bin_pass[b], 1e-6) for b, _, _ in MAG_BINS}
            w_sum = sum(w_raw.values())
            w_norm = {b: v / w_sum for b, v in w_raw.items()}

            surv_m = sum(w_norm[b] * bin_m[b] for b in w_norm)
            surv_dm = sum(w_norm[b] * bin_dm[b] for b in w_norm)
            surv_dmR = sum(w_norm[b] * bin_dmR[b] for b in w_norm)
            jk_surv_m = sum(w_norm[b] * bin_jk_m[b] for b in w_norm)
            jk_surv_dm = sum(w_norm[b] * bin_jk_dm[b] for b in w_norm)
            jk_surv_dmR = sum(w_norm[b] * bin_jk_dmR[b] for b in w_norm)
            surv_m_err = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_surv_m - np.mean(jk_surv_m)) ** 2)))
            surv_dm_err = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_surv_dm - np.mean(jk_surv_dm)) ** 2))) if ref_name is not None else 0.0
            surv_dmR_err = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_surv_dmR - np.mean(jk_surv_dmR)) ** 2))) if ref_name is not None else 0.0
            arm_res["survey"] = {
                "m": float(surv_m),
                "m_err": surv_m_err,
                "dm": float(surv_dm),
                "dm_err": surv_dm_err,
                "dm_R": float(surv_dmR),
                "dm_R_err": surv_dmR_err,
                "weights": w_norm,
            }
            out[mode][aname] = arm_res
    return out


def run_suite(gals: list[dict], pop_fracs: dict[str, float], arms: list[dict], ref_map: dict[str, str], n_proc: int, seed_base: int) -> dict:
    fks = sorted({fk for arm in arms for fk in list(arm["img_fks"].values()) + list(arm["corr_fks"].values())})
    tasks = [(i, gal, arms, seed_base) for i, gal in enumerate(gals)]
    n_pairs = len(gals)
    arm_data = {
        arm["name"]: (
            np.full((n_pairs, 4, 3), np.nan),
            np.full((n_pairs, 4, 3), np.nan),
            np.full((n_pairs, 4, 3), np.nan),
            np.zeros((n_pairs, 4, 3), dtype=np.int8),
        )
        for arm in arms
    }
    bins_arr = np.empty(n_pairs, dtype=object)

    t0 = time.perf_counter()
    with Pool(processes=n_proc, initializer=_init_worker, initargs=(fks,)) as pool:
        for done, (pidx, bname, rpair) in enumerate(pool.imap_unordered(_worker_pair, tasks, chunksize=25), 1):
            bins_arr[pidx] = bname
            for aname, (ga, sa, ta, oa) in rpair.items():
                arm_data[aname][0][pidx] = ga
                arm_data[aname][1][pidx] = sa
                arm_data[aname][2][pidx] = ta
                arm_data[aname][3][pidx] = oa
            if done % 500 == 0 or done == n_pairs:
                print(f"  progress: {done}/{n_pairs} pairs ({time.perf_counter() - t0:.1f} s)", flush=True)

    summary = summarize_arms(arm_data, bins_arr, pop_fracs, ref_map)
    return summary


def print_table(title: str, summary: dict, mode: str = "snr10_fixed", field: str = "dm"):
    err_field = f"{field}_err"
    print(f"\n=== {title} [{mode} | {field}] (in 1e-3) ===")
    hdr = f"{'Arm':26s} | {'21-22':>13s} | {'22-23':>13s} | {'23-23.75':>13s} | {'23.75-24.5':>13s} | {'Survey':>14s}"
    print(hdr)
    print("-" * len(hdr))
    for aname, d in summary[mode].items():
        cells = []
        for bname, _, _ in MAG_BINS:
            b = d["bins"][bname]
            cells.append(f"{b[field]:+6.2f}±{b[err_field]:4.2f}")
        s = d["survey"]
        print(
            f"{aname:26s} | "
            + " | ".join(f"{c:>13s}" for c in cells)
            + f" | {s[field]:+6.2f}±{s[err_field]:4.2f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["1", "2", "1b"], required=True)
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--outdir", type=str, default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.part == "1":
        # Part 1A: FusionFilter on CFIS r Lanczos-3 + Subaru r+z Lanczos-5 (2,000 pairs)
        print("Running Part 1A: FusionFilter CFIS r Lanczos-3 & Subaru r+z (2,000 Q1 pairs)...", flush=True)
        gals, pop_fracs = load_euclid_q1_sample([250, 400, 600, 750], seed=1901)
        arms = [
            {"name": "r_white_white", "bands": ["r"], "engine": "fusion", "img_fks": {"r": "white"}, "corr_fks": {"r": "white"}},
            {"name": "r_cfis_matched", "bands": ["r"], "engine": "fusion", "img_fks": {"r": "cfis_lanczos3"}, "corr_fks": {"r": "cfis_lanczos3"}},
            {"name": "r_cfis_white", "bands": ["r"], "engine": "fusion", "img_fks": {"r": "cfis_lanczos3"}, "corr_fks": {"r": "white"}},
            {"name": "r_cfis_matched_rot45", "bands": ["r"], "engine": "fusion", "img_fks": {"r": "cfis_lanczos3"}, "corr_fks": {"r": "cfis_lanczos3"}, "axis": 2},
            {"name": "r_cfis_white_rot45", "bands": ["r"], "engine": "fusion", "img_fks": {"r": "cfis_lanczos3"}, "corr_fks": {"r": "white"}, "axis": 2},
            {"name": "r_cfis_white_sigeff", "bands": ["r"], "engine": "fusion", "img_fks": {"r": "cfis_lanczos3"}, "corr_fks": {"r": "white"}, "wt_scale": 1.313},
            {"name": "rz_white_white", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "white"}, "corr_fks": {"r": "white", "z": "white"}},
            {"name": "rz_subaru_matched", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "subaru_z"}, "corr_fks": {"r": "white", "z": "subaru_z"}},
            {"name": "rz_subaru_white", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "subaru_z"}, "corr_fks": {"r": "white", "z": "white"}},
        ]
        ref_map = {
            "r_white_white": "r_white_white",
            "r_cfis_matched": "r_white_white",
            "r_cfis_white": "r_cfis_matched",
            "r_cfis_matched_rot45": "r_cfis_matched_rot45",
            "r_cfis_white_rot45": "r_cfis_matched_rot45",
            "r_cfis_white_sigeff": "r_cfis_matched",
            "rz_white_white": "rz_white_white",
            "rz_subaru_matched": "rz_white_white",
            "rz_subaru_white": "rz_subaru_matched",
        }
        summary = run_suite(gals, pop_fracs, arms, ref_map, args.nproc, seed_base=100000)
        # Compute PSF-weighted effective power ratios
        peff = {
            "cfis_r_over_white": psf_weighted_power(make_noise_filter("cfis_lanczos3"), "r"),
            "subaru_z_over_white": psf_weighted_power(make_noise_filter("subaru_z"), "z"),
            "subaru_g_over_white": psf_weighted_power(make_noise_filter("subaru_g"), "g"),
        }
        payload = {"part": "1A_fusion", "pop_fracs": pop_fracs, "peff": peff, "summary": summary}
        (outdir / "part1a_fusion.json").write_text(json.dumps(payload, indent=2))
        for m in ("snr10_fixed", "unions_joint"):
            print_table("Part 1A (FusionFilter)", summary, m, "dm")
            print_table("Part 1A (FusionFilter)", summary, m, "dm_R")

    elif args.part == "1b":
        # Part 1B: Stock ngmix fixnoise=True on CFIS r Lanczos-3 + Subaru r+z (1,000 pairs)
        print("Running Part 1B: Stock ngmix fixnoise=True CFIS r & Subaru r+z (1,000 Q1 pairs)...", flush=True)
        gals, pop_fracs = load_euclid_q1_sample([125, 200, 300, 375], seed=1902)
        arms = [
            {"name": "r_cfis_matched_fn", "bands": ["r"], "engine": "fixnoise", "img_fks": {"r": "cfis_lanczos3"}, "corr_fks": {"r": "cfis_lanczos3"}},
            {"name": "r_cfis_white_fn", "bands": ["r"], "engine": "fixnoise", "img_fks": {"r": "cfis_lanczos3"}, "corr_fks": {"r": "white"}},
            {"name": "rz_subaru_matched_fn", "bands": ["r", "z"], "engine": "fixnoise", "img_fks": {"r": "white", "z": "subaru_z"}, "corr_fks": {"r": "white", "z": "subaru_z"}},
            {"name": "rz_subaru_white_fn", "bands": ["r", "z"], "engine": "fixnoise", "img_fks": {"r": "white", "z": "subaru_z"}, "corr_fks": {"r": "white", "z": "white"}},
        ]
        ref_map = {
            "r_cfis_matched_fn": "r_cfis_matched_fn",
            "r_cfis_white_fn": "r_cfis_matched_fn",
            "rz_subaru_matched_fn": "rz_subaru_matched_fn",
            "rz_subaru_white_fn": "rz_subaru_matched_fn",
        }
        summary = run_suite(gals, pop_fracs, arms, ref_map, args.nproc, seed_base=200000)
        payload = {"part": "1B_fixnoise", "pop_fracs": pop_fracs, "summary": summary}
        (outdir / "part1b_fixnoise.json").write_text(json.dumps(payload, indent=2))
        for m in ("snr10_fixed", "unions_joint"):
            print_table("Part 1B (Stock ngmix fixnoise)", summary, m, "dm")
            print_table("Part 1B (Stock ngmix fixnoise)", summary, m, "dm_R")

    elif args.part == "2":
        # Part 2: Row 8 & Cail's 0 +- 1 prior across r+g, r+z, r+g+z under FusionFilter (2,000 pairs)
        print("Running Part 2: Row 8 & Subaru g/z COADD_NOISE scatter under FusionFilter (2,000 Q1 pairs)...", flush=True)
        gals, pop_fracs = load_euclid_q1_sample([250, 400, 600, 750], seed=1903)
        arms = [
            # r+g
            {"name": "rg_matched", "bands": ["r", "g"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g"}, "corr_fks": {"r": "white", "g": "subaru_g"}},
            {"name": "rg_unrepaired_white", "bands": ["r", "g"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g"}, "corr_fks": {"r": "white", "g": "white"}},
            {"name": "rg_fov_center", "bands": ["r", "g"], "engine": "fusion", "img_fks": {"r": "white", "g": "lanczos5_center"}, "corr_fks": {"r": "white", "g": "subaru_g"}},
            {"name": "rg_fov_edge", "bands": ["r", "g"], "engine": "fusion", "img_fks": {"r": "white", "g": "lanczos5_edge"}, "corr_fks": {"r": "white", "g": "subaru_g"}},
            {"name": "rg_row8_p1p5", "bands": ["r", "g"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g_dP_+0.015"}, "corr_fks": {"r": "white", "g": "subaru_g"}},
            {"name": "rg_row8_p5p0", "bands": ["r", "g"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g_dP_+0.050"}, "corr_fks": {"r": "white", "g": "subaru_g"}},
            {"name": "rg_row8_m5p0", "bands": ["r", "g"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g_dP_-0.050"}, "corr_fks": {"r": "white", "g": "subaru_g"}},
            {"name": "rg_aniso5", "bands": ["r", "g"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g_aniso5"}, "corr_fks": {"r": "white", "g": "subaru_g"}},
            # r+z
            {"name": "rz_matched", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "subaru_z"}, "corr_fks": {"r": "white", "z": "subaru_z"}},
            {"name": "rz_fov_center", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "lanczos5_center"}, "corr_fks": {"r": "white", "z": "subaru_z"}},
            {"name": "rz_fov_edge", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "lanczos5_edge"}, "corr_fks": {"r": "white", "z": "subaru_z"}},
            {"name": "rz_row8_p1p5", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "subaru_z_dP_+0.015"}, "corr_fks": {"r": "white", "z": "subaru_z"}},
            {"name": "rz_row8_p5p0", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "subaru_z_dP_+0.050"}, "corr_fks": {"r": "white", "z": "subaru_z"}},
            {"name": "rz_row8_m5p0", "bands": ["r", "z"], "engine": "fusion", "img_fks": {"r": "white", "z": "subaru_z_dP_-0.050"}, "corr_fks": {"r": "white", "z": "subaru_z"}},
            # r+g+z
            {"name": "rgz_matched", "bands": ["r", "g", "z"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g", "z": "subaru_z"}, "corr_fks": {"r": "white", "g": "subaru_g", "z": "subaru_z"}},
            {"name": "rgz_unrepaired_white", "bands": ["r", "g", "z"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g", "z": "subaru_z"}, "corr_fks": {"r": "white", "g": "white", "z": "white"}},
            {"name": "rgz_g_p5p0", "bands": ["r", "g", "z"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g_dP_+0.050", "z": "subaru_z"}, "corr_fks": {"r": "white", "g": "subaru_g", "z": "subaru_z"}},
            {"name": "rgz_gz_p1p5", "bands": ["r", "g", "z"], "engine": "fusion", "img_fks": {"r": "white", "g": "subaru_g_dP_+0.015", "z": "subaru_z_dP_+0.015"}, "corr_fks": {"r": "white", "g": "subaru_g", "z": "subaru_z"}},
            {"name": "rgz_fov_center", "bands": ["r", "g", "z"], "engine": "fusion", "img_fks": {"r": "white", "g": "lanczos5_center", "z": "lanczos5_center"}, "corr_fks": {"r": "white", "g": "subaru_g", "z": "subaru_z"}},
            {"name": "rgz_fov_edge", "bands": ["r", "g", "z"], "engine": "fusion", "img_fks": {"r": "white", "g": "lanczos5_edge", "z": "lanczos5_edge"}, "corr_fks": {"r": "white", "g": "subaru_g", "z": "subaru_z"}},
        ]
        ref_map = {}
        for arm in arms:
            n = arm["name"]
            if n.startswith("rgz_"):
                ref_map[n] = "rgz_matched"
            elif n.startswith("rg_"):
                ref_map[n] = "rg_matched"
            else:
                ref_map[n] = "rz_matched"

        summary = run_suite(gals, pop_fracs, arms, ref_map, args.nproc, seed_base=300000)
        peff = {}
        for fk, b in [
            ("subaru_g", "g"), ("lanczos5_center", "g"), ("lanczos5_edge", "g"),
            ("subaru_g_dP_+0.015", "g"), ("subaru_g_dP_+0.050", "g"), ("subaru_g_dP_-0.050", "g"),
            ("subaru_z", "z"), ("lanczos5_center", "z"), ("lanczos5_edge", "z"),
            ("subaru_z_dP_+0.015", "z"), ("subaru_z_dP_+0.050", "z"), ("subaru_z_dP_-0.050", "z"),
        ]:
            peff[f"{fk}_{b}"] = psf_weighted_power(make_noise_filter(fk), b)

        payload = {"part": "2_row8_fusion", "pop_fracs": pop_fracs, "peff": peff, "summary": summary}
        (outdir / "part2_row8_fusion.json").write_text(json.dumps(payload, indent=2))
        for m in ("snr10_fixed", "unions_joint"):
            print_table("Part 2 (Row 8 & Subaru Scatter)", summary, m, "dm")
            print_table("Part 2 (Row 8 & Subaru Scatter)", summary, m, "dm_R")


if __name__ == "__main__":
    main()
