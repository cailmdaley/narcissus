"""Row 12 of where-we-depart-from-des-and-rubin: negative band flux in ShapePipe multi-band s2n.

Tests ShapePipe's exact FusionFilter + fit_gauss (numba_metacal) on:
  1. Uncensored real-sky CLAUDS+HSC ELAIS-N1 census of F_r < 0, F_g < 0, F_z < 0 rates
     at UNIONS r+g+z, r+z, and r+g depths (S/N > 7 and S/N > 10).
  2. Dropout stress tests (r-dropouts in r+z & r+g+z with SNR_r in {0, 0.5, 1, 2};
     g-dropouts in r+g+z with SNR_g = 0; plus rot45 axis=2 check and F_b >= 0 fit-prior test)
     comparing ShapePipe unsigned s2n_sp, DES signed s2n_signed, and positive-band s2n_pos
     with paired +-gamma noise cancellation and 90-degree shape-noise pairs.
  3. Full realistic faint-end UNIONS r+g+z population (CLAUDS+HSC ELAIS-N1 colors +
     Euclid Q1 EDF-N morphologies, S/N_true in [5.5, 30], including r >= 24.5).
"""

from __future__ import annotations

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
from astropy.io import fits
from scipy.stats import norm

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path.home() / "Documents/work/shapepipe-frostz/src"))
from shapepipe.modules.ngmix_package import numba_metacal as nm

# UNIONS band constants (exact match to ShapePipe edge and Run 17-19)
SCALE = {"r": 0.1870, "g": 0.1858, "z": 0.1858}
NOISE = {"r": 0.0077, "g": 0.0052, "z": 0.0139}
FWHM = {"r": 0.70, "g": 0.84, "z": 0.60}
PSF_E = {"r": (0.025, -0.015), "g": (-0.020, 0.025), "z": (0.015, 0.020)}
BETA_PSF = 3.0
STAMP_SIZE = 51
REACH = 8
WIDE_SIZE = STAMP_SIZE + 2 * REACH  # 67
ZP_UJY = 23.9
GAMMA_TRUE = 0.02
METACAL_STEP = 0.01

COADD_NOISE = {
    "z": np.array([-0.0592, 0.0449, -0.0271, 0.0107, -0.0031, 0.0010]),
    "g": np.array([-0.0519, 0.0398, -0.0229, 0.0097, -0.0022, 0.0010]),
}


def make_noise_filter(kind: str, n: int) -> np.ndarray:
    """Build rfft2 amplitude filter sqrt(PSD) for white or ShapePipe COADD_NOISE."""
    if kind == "white":
        return np.ones((n, n // 2 + 1), dtype=np.float64)
    if kind in ("hsc_z", "hsc_g"):
        b = kind.split("_")[1]
        c = COADD_NOISE[b]
        c1d = np.zeros(n, dtype=np.float64)
        c1d[0] = 1.0
        for lag, val in enumerate(c, start=1):
            c1d[lag] = val
            c1d[-lag] = val
        acf = np.outer(c1d, c1d)
        psd = np.real(np.fft.rfft2(acf))
        psd = np.maximum(psd, 1e-6)
        # Normalize so spatial variance is 1
        psd /= np.mean(np.fft.irfft2(psd, s=(n, n))[0, 0])
        return np.sqrt(psd)
    raise ValueError(f"Unknown noise filter: {kind}")


def apply_noise_filter(white_wide: np.ndarray, filt: np.ndarray, sigma: float) -> np.ndarray:
    out = np.fft.irfft2(np.fft.rfft2(white_wide) * filt, s=(WIDE_SIZE, WIDE_SIZE))
    return out[REACH:-REACH, REACH:-REACH] * sigma


def load_euclid_morphologies(n_max: int = 8000, seed: int = 20261231) -> list[dict]:
    """Load real Euclid Q1 EDF-N faint galaxy morphologies (re, n, q, pa)."""
    base = Path.home() / "data/public/euclid/q1"
    cols = ["point_like_prob", "sersic_re", "sersic_n", "sersic_q", "sersic_angle"]
    t = pq.read_table(base / "edfn_mer_morph.parquet", columns=cols)
    plp = t["point_like_prob"].to_numpy(zero_copy_only=False).astype(np.float64)
    gmask = plp < 0.1
    re_raw = t["sersic_re"].to_numpy(zero_copy_only=False).astype(np.float64)[gmask]
    sn_raw = t["sersic_n"].to_numpy(zero_copy_only=False).astype(np.float64)[gmask]
    sq_raw = t["sersic_q"].to_numpy(zero_copy_only=False).astype(np.float64)[gmask]
    sa_raw = t["sersic_angle"].to_numpy(zero_copy_only=False).astype(np.float64)[gmask]
    re_arc = re_raw * 0.1 if np.nanmedian(re_raw[np.isfinite(re_raw) & (re_raw > 0)]) > 1.5 else re_raw
    re_arc = np.where(np.isfinite(re_arc) & (re_arc > 0.05), re_arc, 0.35)
    n_ser = np.where(np.isfinite(sn_raw) & (sn_raw > 0.3), np.clip(sn_raw, 0.5, 4.0), 1.0)
    q_ser = np.where(np.isfinite(sq_raw) & (sq_raw > 0.1), np.clip(sq_raw, 0.15, 1.0), 0.7)
    pa_rad = np.where(np.isfinite(sa_raw), np.deg2rad(sa_raw), 0.0)
    # Keep typical faint lensing-sized galaxies (exclude bright-object stray-light re > 1.2")
    ok = (re_arc >= 0.10) & (re_arc <= 1.0)
    idx_ok = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx_ok, size=min(n_max, len(idx_ok)), replace=False)
    return [
        {"re": float(re_arc[i]), "n": float(n_ser[i]), "q": float(q_ser[i]), "pa_rad": float(pa_rad[i])}
        for i in pick
    ]


def run_clauds_census() -> tuple[dict, list[dict]]:
    """Run uncensored real-sky census on CLAUDS+HSC ELAIS-N1 and return a stratified faint sample."""
    path = Path.home() / "data/public/clauds-hsc/ELAIS-N1_6bands-SExtractor-Lephare.fits"
    with fits.open(path, memmap=True) as hdul:
        d = hdul[1].data
        sel = (d["OBJ_TYPE"] == 0) & ((d["FLAG_FIELD"] & 3) == 3) & (d["MASK"] == 0)
        m_g = np.asarray(d["g"][sel], dtype=np.float64)
        m_r = np.asarray(d["r"][sel], dtype=np.float64)
        m_z = np.asarray(d["z"][sel], dtype=np.float64)

    def mag_to_ujy(m):
        ok = np.isfinite(m) & (m > 10.0) & (m < 35.0)
        out = np.zeros_like(m)
        out[ok] = 10.0 ** ((ZP_UJY - m[ok]) / 2.5)
        return out

    fg, fr, fz = mag_to_ujy(m_g), mag_to_ujy(m_r), mag_to_ujy(m_z)
    # Effective post-FusionFilter 1-sigma flux for typical faint UNIONS galaxy (re=0.35")
    sig_mcal = {"r": 0.077, "g": 0.060, "z": 0.126}
    snr = {"r": fr / sig_mcal["r"], "g": fg / sig_mcal["g"], "z": fz / sig_mcal["z"]}
    mr_eff = np.where(fr > 0, ZP_UJY - 2.5 * np.log10(np.maximum(fr, 1e-12)), 35.0)

    census = {"n_total_clean": int(len(fr)), "combos": {}}
    for name, bs in [("r+g+z", ("r", "g", "z")), ("r+z", ("r", "z")), ("r+g", ("r", "g"))]:
        s_tot = np.sqrt(sum(snr[b] ** 2 for b in bs))
        census["combos"][name] = {}
        for cut in (7.0, 10.0):
            m = s_tot >= cut
            n = int(m.sum())
            m_lt245 = m & (mr_eff < 24.5)
            m_ge245 = m & (mr_eff >= 24.5)
            m_ge255 = m & (mr_eff >= 25.5)
            p_neg_any = 1.0 - np.prod([1.0 - norm.cdf(-snr[b][m]) for b in bs], axis=0)
            census["combos"][name][f"sn{int(cut)}"] = {
                "n": n,
                "frac_r_ge_245": float(m_ge245.sum() / n),
                "frac_r_ge_255": float(m_ge255.sum() / n),
                "p_neg_r_all": float(norm.cdf(-snr["r"][m]).mean()),
                "p_neg_r_lt245": float(norm.cdf(-snr["r"][m_lt245]).mean()) if m_lt245.sum() else 0.0,
                "p_neg_r_ge245": float(norm.cdf(-snr["r"][m_ge245]).mean()) if m_ge245.sum() else 0.0,
                "p_neg_r_ge255": float(norm.cdf(-snr["r"][m_ge255]).mean()) if m_ge255.sum() else 0.0,
                "p_neg_g_all": float(norm.cdf(-snr["g"][m]).mean()),
                "p_neg_z_all": float(norm.cdf(-snr["z"][m]).mean()),
                "p_neg_any": float(p_neg_any.mean()),
            }

    # Sample 2,000 realistic faint galaxies from S/N_rgz in [5.5, 30.0] (includes Eddington scatter across 7 & 10)
    s_rgz = np.sqrt(snr["r"] ** 2 + snr["g"] ** 2 + snr["z"] ** 2)
    faint_pool = np.flatnonzero((s_rgz >= 5.5) & (s_rgz <= 30.0))
    rng = np.random.default_rng(20261231)
    pick = rng.choice(faint_pool, size=2000, replace=False)
    faint_fluxes = [
        {"fr": float(fr[i]), "fg": float(fg[i]), "fz": float(fz[i]), "mag_r": float(mr_eff[i])}
        for i in pick
    ]
    return census, faint_fluxes


# Worker globals
_G_PSF_GS = {}
_G_PSF_IM = {}
_G_JMAT = {}
_G_VS = {}
_G_US = {}
_G_AREA = {}
_G_PRIOR_SP = None
_G_PRIOR_POS = None
_G_FILTERS = {}


def _init_worker():
    global _G_PSF_GS, _G_PSF_IM, _G_JMAT, _G_VS, _G_US, _G_AREA, _G_PRIOR_SP, _G_PRIOR_POS, _G_FILTERS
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
    F_prior_sp = ngmix.priors.FlatPrior(-1.0e4, 1.0e9, rng=rng)
    F_prior_pos = ngmix.priors.FlatPrior(1.0e-6, 1.0e9, rng=rng)
    _G_PRIOR_SP = ngmix.joint_prior.PriorSimpleSep(cen_prior, g_prior, T_prior, F_prior_sp)
    _G_PRIOR_POS = ngmix.joint_prior.PriorSimpleSep(cen_prior, g_prior, T_prior, F_prior_pos)

    for fk in ("white", "hsc_g", "hsc_z"):
        _G_FILTERS[fk] = make_noise_filter(fk, WIDE_SIZE)


def _render_galaxy(gal: dict, bands: tuple[str, ...], pa_offset: float, g1_true: float, g2_true: float) -> dict[str, np.ndarray]:
    e_mag = (1.0 - gal["q"]) / (1.0 + gal["q"])
    pa = gal["pa_rad"] + pa_offset
    out = {}
    for b in bands:
        flux = gal[f"f{b}"]
        if flux <= 0.0:
            out[b] = np.zeros((STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
            continue
        prof = galsim.Sersic(n=gal["n"], half_light_radius=gal["re"], flux=flux)
        if e_mag > 1e-4:
            prof = prof.shear(g1=e_mag * np.cos(2.0 * pa), g2=e_mag * np.sin(2.0 * pa))
        prof = prof.shear(g1=g1_true, g2=g2_true)
        conv = galsim.Convolve([prof, _G_PSF_GS[b]])
        out[b] = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE[b]).array.astype(np.float64)
    return out


def _fit_fusion_all_s2n(
    sig_ims: dict[str, np.ndarray],
    w_img: dict[str, np.ndarray],
    w_corr: dict[str, np.ndarray],
    bands: tuple[str, ...],
    axis: int = 1,
    positive_flux_prior: bool = False,
) -> dict[str, np.ndarray]:
    """Run ShapePipe exact FusionFilter + fit_gauss for noshear, p, m along axis (1 or 2).

    Computes s2n_sp (ShapePipe unsigned), s2n_signed (DES Row 12 signed), and
    s2n_pos (non-negative band clamp) from the exact same fit.
    """
    n_b = len(bands)
    idx_types = (0, 1, 2) if axis == 1 else (0, 3, 4)
    fk_map = {"r": "white", "g": "hsc_g", "z": "hsc_z"}

    ims_per_type = [np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64) for _ in range(3)]
    wts = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    psf_T = np.empty(n_b, dtype=np.float64)
    vs = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    us = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    areas = np.empty(n_b, dtype=np.float64)
    band_ids = np.arange(n_b, dtype=np.int64)
    flux_inits = []

    for bi, b in enumerate(bands):
        sigma = NOISE[b]
        n_img = apply_noise_filter(w_img[b], _G_FILTERS[fk_map[b]], sigma)
        n_corr = apply_noise_filter(w_corr[b], _G_FILTERS[fk_map[b]], sigma)
        obs = sig_ims[b] + n_img
        # Exact ShapePipe FusionFilter (repaired 73a766c79)
        mc_ims, sig_rec, nvf = nm.metacal_epoch(obs, n_corr, _G_PSF_IM[b], _G_JMAT[b])
        for ti, mt in enumerate(idx_types):
            ims_per_type[ti][bi] = mc_ims[mt]
        wts[bi] = 1.0 / (sigma * sigma * nvf)
        psf_T[bi] = 2.0 * sig_rec * sig_rec
        vs[bi] = _G_VS[b]
        us[bi] = _G_US[b]
        areas[bi] = _G_AREA[b]
        flux_inits.append(max(float(sig_ims[b].sum()), 0.1))

    t_psf_ref = float(psf_T[0])
    prior = _G_PRIOR_POS if positive_flux_prior else _G_PRIOR_SP
    init = np.array([0.0, 0.0, 0.0, 0.0, 0.25] + flux_inits, dtype=np.float64)

    g_out = np.full(3, np.nan)
    t_rat = np.full(3, np.nan)
    s2n_sp = np.full(3, np.nan)
    s2n_signed = np.full(3, np.nan)
    s2n_pos = np.full(3, np.nan)
    fluxes_out = np.full((3, n_b), np.nan)
    ok = np.zeros(3, dtype=bool)
    g_col = 0 if axis == 1 else 1

    for ti in range(3):
        res = nm.fit_gauss(
            init, ims_per_type[ti], wts, vs, us, areas, psf_T, prior,
            band=band_ids,
        )
        if res["flags"] != 0:
            continue
        pars = res["pars"]
        fluxes = np.asarray(pars[5:], dtype=np.float64)
        if not np.all(np.isfinite(pars)):
            continue
        g_out[ti] = float(res["g"][g_col])
        t_rat[ti] = float(res["T"]) / t_psf_ref
        fluxes_out[ti] = fluxes

        # Exact ShapePipe s2n_sp
        s2n_sp[ti] = float(res["s2n"])

        # Per-band s2n_band from numba_metacal.py:1714
        sb = np.asarray(res["s2n_band"], dtype=np.float64)
        sb2 = np.maximum(sb, 0.0) ** 2
        den_tot = float(np.sum(sb2))
        if den_tot > 0:
            sgn = np.where(fluxes >= 0.0, 1.0, -1.0)
            s2n_signed[ti] = float(np.sum(sgn * sb2) / np.sqrt(den_tot))
            pos_mask = fluxes > 0.0
            den_pos = float(np.sum(sb2[pos_mask]))
            s2n_pos[ti] = float(np.sqrt(den_pos)) if den_pos > 0 else 0.0
        else:
            s2n_signed[ti] = 0.0
            s2n_pos[ti] = 0.0
        ok[ti] = True

    return {
        "g": g_out, "t_rat": t_rat, "s2n_sp": s2n_sp,
        "s2n_signed": s2n_signed, "s2n_pos": s2n_pos,
        "fluxes": fluxes_out, "ok": ok,
    }


def _worker_task(args):
    gal, bands, axis, seed, positive_flux_prior = args
    rng = np.random.default_rng(seed)
    # Two 90-degree rotated realizations, paired +-gamma with identical noise draws
    res_list = []
    for pa_off in (0.0, 0.5 * np.pi):
        w_img = {b: rng.standard_normal((WIDE_SIZE, WIDE_SIZE)) for b in bands}
        w_corr = {b: rng.standard_normal((WIDE_SIZE, WIDE_SIZE)) for b in bands}
        pair = {}
        for sign_lbl, gval in (("p", +GAMMA_TRUE), ("m", -GAMMA_TRUE)):
            g1t = gval if axis == 1 else 0.0
            g2t = gval if axis == 2 else 0.0
            sig = _render_galaxy(gal, bands, pa_off, g1t, g2t)
            pair[sign_lbl] = _fit_fusion_all_s2n(
                sig, w_img, w_corr, bands, axis=axis,
                positive_flux_prior=positive_flux_prior,
            )
        res_list.append(pair)
    return res_list


def score_ensemble(pairs_list: list[list[dict]], bands: tuple[str, ...], sn_cuts=(7.0, 10.0), n_boot: int = 400) -> dict:
    """Compute paired +-gamma m, R_gamma, R_S, and paired Delta m between s2n_sp, s2n_signed, s2n_pos."""
    n_gal = len(pairs_list)
    # Flatten 90-deg pairs per galaxy -> average over 2 orientations per galaxy so bootstrap unit is 1 galaxy
    out = {}
    for cut in sn_cuts:
        cut_key = f"sn{int(cut)}"
        # Per-galaxy contributions for each s2n mode:
        # num_g = 0.5 * (e_p - e_m) / GAMMA_TRUE  (weighted by selection mask on noshear)
        # R_gamma = 0.5 * ((e_1p - e_1m)_p + (e_1p - e_1m)_m) / (2 * METACAL_STEP)
        # R_S: selection response on noshear shapes selected on 1p vs 1m
        modes = ("s2n_sp", "s2n_signed", "s2n_pos")
        per_gal = {
            m: {
                "dg_p": np.zeros(n_gal), "dg_m": np.zeros(n_gal),
                "n_p": np.zeros(n_gal), "n_m": np.zeros(n_gal),
                "rg_p": np.zeros(n_gal), "rg_m": np.zeros(n_gal),
                "rs_num_p": np.zeros(n_gal), "rs_num_m": np.zeros(n_gal),
                "n_1p_p": np.zeros(n_gal), "n_1m_p": np.zeros(n_gal),
                "n_1p_m": np.zeros(n_gal), "n_1m_m": np.zeros(n_gal),
                "neg_band": np.zeros((n_gal, len(bands))),
                "neg_any": np.zeros(n_gal),
            }
            for m in modes
        }

        for gi, rot_pairs in enumerate(pairs_list):
            for pair in rot_pairs:
                for slbl in ("p", "m"):
                    d = pair[slbl]
                    ok = d["ok"]
                    tr = d["t_rat"]
                    g = d["g"]
                    fl = d["fluxes"]
                    for m in modes:
                        sn = d[m]
                        sel0 = ok[0] and (sn[0] >= cut) and (sn[0] <= 500.0) and (tr[0] > 0.2) and (tr[0] <= 9.0)
                        selp = ok[1] and (sn[1] >= cut) and (sn[1] <= 500.0) and (tr[1] > 0.2) and (tr[1] <= 9.0)
                        selm = ok[2] and (sn[2] >= cut) and (sn[2] <= 500.0) and (tr[2] > 0.2) and (tr[2] <= 9.0)
                        # Pure response uses noshear selection (and valid 1p, 1m fits)
                        if sel0 and ok[1] and ok[2]:
                            per_gal[m][f"dg_{slbl}"][gi] += g[0]
                            per_gal[m][f"n_{slbl}"][gi] += 1.0
                            per_gal[m][f"rg_{slbl}"][gi] += (g[1] - g[2]) / (2.0 * METACAL_STEP)
                            neg_b = (fl[0] < 0.0).astype(float)
                            per_gal[m]["neg_band"][gi] += neg_b
                            if np.any(fl[0] < 0.0):
                                per_gal[m]["neg_any"][gi] += 1.0
                        # Selection response: <g_noshear>_{sel_1p} - <g_noshear>_{sel_1m}
                        if ok[0] and selp:
                            per_gal[m][f"rs_num_{slbl}"][gi] += g[0]
                            per_gal[m][f"n_1p_{slbl}"][gi] += 1.0
                        if ok[0] and selm:
                            per_gal[m][f"rs_num_{slbl}"][gi] -= g[0]
                            per_gal[m][f"n_1m_{slbl}"][gi] += 1.0

        def calc_stats(pg, idx):
            n_p = pg["n_p"][idx].sum()
            n_m = pg["n_m"][idx].sum()
            if n_p < 10 or n_m < 10:
                return np.nan, np.nan, np.nan, np.nan
            g_p = pg["dg_p"][idx].sum() / n_p
            g_m = pg["dg_m"][idx].sum() / n_m
            dg_true = (g_p - g_m) / (2.0 * GAMMA_TRUE)
            rg = 0.5 * (pg["rg_p"][idx].sum() / n_p + pg["rg_m"][idx].sum() / n_m)
            # Exact metadetection R_S: (<g_0>_{1p} - <g_0>_{1m}) / (2 * step)
            # Averaged over +gamma and -gamma skies!
            # Wait: compute exact mean on 1p and 1m separately:
            # Here rs_num_p = sum_{sel_1p} g_0 - sum_{sel_1m} g_0;
            # Since <g_0>_{1p} - <g_0>_{1m} = sum_{1p}/N_{1p} - sum_{1m}/N_{1m},
            # and we only stored the difference, let's check if N_1p == N_1m:
            # Wait: to be 100% exact even when N_1p != N_1m, let's use exact sum_1p / N_1p - sum_1m / N_1m!
            return dg_true, rg, n_p + n_m

        # Recompute with exact sum_1p and sum_1m tracked separately
        # (Quick exact pass over pairs_list for clean sum_1p / sum_1m)
        s1p = {m: {"p": np.zeros(n_gal), "m": np.zeros(n_gal)} for m in modes}
        s1m = {m: {"p": np.zeros(n_gal), "m": np.zeros(n_gal)} for m in modes}
        for gi, rot_pairs in enumerate(pairs_list):
            for pair in rot_pairs:
                for slbl in ("p", "m"):
                    d = pair[slbl]
                    ok, tr, g = d["ok"], d["t_rat"], d["g"]
                    if not ok[0]:
                        continue
                    for m in modes:
                        sn = d[m]
                        if ok[1] and (sn[1] >= cut) and (sn[1] <= 500.0) and (tr[1] > 0.2) and (tr[1] <= 9.0):
                            s1p[m][slbl][gi] += g[0]
                        if ok[2] and (sn[2] >= cut) and (sn[2] <= 500.0) and (tr[2] > 0.2) and (tr[2] <= 9.0):
                            s1m[m][slbl][gi] += g[0]

        def full_m(m_name, idx):
            pg = per_gal[m_name]
            n_p = pg["n_p"][idx].sum()
            n_m = pg["n_m"][idx].sum()
            n1p_p, n1m_p = pg["n_1p_p"][idx].sum(), pg["n_1m_p"][idx].sum()
            n1p_m, n1m_m = pg["n_1p_m"][idx].sum(), pg["n_1m_m"][idx].sum()
            if min(n_p, n_m, n1p_p, n1m_p, n1p_m, n1m_m) < 10:
                return np.nan, np.nan, np.nan, np.nan
            g_p = pg["dg_p"][idx].sum() / n_p
            g_m = pg["dg_m"][idx].sum() / n_m
            dg_true = (g_p - g_m) / (2.0 * GAMMA_TRUE)
            rg = 0.5 * (pg["rg_p"][idx].sum() / n_p + pg["rg_m"][idx].sum() / n_m)
            rs_p = (s1p[m_name]["p"][idx].sum() / n1p_p - s1m[m_name]["p"][idx].sum() / n1m_p) / (2.0 * METACAL_STEP)
            rs_m = (s1p[m_name]["m"][idx].sum() / n1p_m - s1m[m_name]["m"][idx].sum() / n1m_m) / (2.0 * METACAL_STEP)
            rs = 0.5 * (rs_p + rs_m)
            rtot = rg + rs
            m_val = (dg_true / rtot - 1.0) * 1e3
            return m_val, rg, rs, rtot

        all_idx = np.arange(n_gal)
        rng_b = np.random.default_rng(42)
        b_idx = rng_b.integers(0, n_gal, size=(n_boot, n_gal))

        cut_res = {}
        m_boots = {}
        for m in modes:
            mv, rg, rs, rtot = full_m(m, all_idx)
            mb = np.array([full_m(m, bi)[0] for bi in b_idx])
            rsb = np.array([full_m(m, bi)[2] for bi in b_idx])
            m_boots[m] = mb
            n_tot = float(per_gal[m]["n_p"].sum() + per_gal[m]["n_m"].sum())
            neg_b_frac = {
                b: float(per_gal[m]["neg_band"][:, bi].sum() / max(n_tot, 1.0))
                for bi, b in enumerate(bands)
            }
            cut_res[m] = {
                "m_1e3": float(mv),
                "m_err_1e3": float(np.nanstd(mb)),
                "R_gamma": float(rg),
                "R_S": float(rs),
                "R_S_err": float(np.nanstd(rsb)),
                "R_tot": float(rtot),
                "n_pass": int(n_tot),
                "frac_neg_any": float(per_gal[m]["neg_any"].sum() / max(n_tot, 1.0)),
                "frac_neg_band": neg_b_frac,
            }

        # Paired differences (cancels shape & sky noise!)
        for other in ("s2n_signed", "s2n_pos"):
            dm = cut_res["s2n_sp"]["m_1e3"] - cut_res[other]["m_1e3"]
            dm_err = float(np.nanstd(m_boots["s2n_sp"] - m_boots[other]))
            cut_res[f"dm_sp_minus_{other}"] = {"val_1e3": float(dm), "err_1e3": dm_err}
            cut_res[f"dn_frac_sp_over_{other}"] = float(
                (cut_res["s2n_sp"]["n_pass"] - cut_res[other]["n_pass"]) / max(cut_res[other]["n_pass"], 1)
            )
        out[cut_key] = cut_res
    return out


def make_dropout_sample(morphs: list[dict], n_gal: int, kind: str, snr_drop: float, seed: int) -> list[dict]:
    """Build realistic Euclid Q1 morphology dropout galaxies with target post-metacal band S/N."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(morphs), size=n_gal, replace=False)
    # Approximate post-metacal 1-sigma flux per galaxy using its re
    gals = []
    for i in idx:
        m = morphs[i]
        sig_gal = m["re"] / 1.678
        sig1 = {}
        for b in ("r", "g", "z"):
            sig_psf = FWHM[b] / 2.35482
            area = 4.0 * np.pi * (sig_psf ** 2 + sig_gal ** 2) / (SCALE[b] ** 2)
            # 1.45x post-FusionFilter factor
            sig1[b] = 1.45 * NOISE[b] * np.sqrt(area)
        if kind == "r_drop_rz":
            # z-detected red r-dropout (S/N_z in [6, 15], S/N_r = snr_drop)
            sn_z = rng.uniform(6.0, 15.0)
            g = dict(m, fr=snr_drop * sig1["r"], fz=sn_z * sig1["z"], fg=0.0)
        elif kind == "r_drop_rgz":
            sn_z = rng.uniform(6.0, 15.0)
            sn_g = rng.uniform(0.0, 1.5)
            g = dict(m, fr=snr_drop * sig1["r"], fz=sn_z * sig1["z"], fg=sn_g * sig1["g"])
        elif kind == "g_drop_rgz":
            # Real red galaxy dropping out in g (S/N_r in [4, 10], S/N_z in [5, 12], S/N_g = snr_drop)
            sn_r = rng.uniform(4.0, 10.0)
            sn_z = rng.uniform(5.0, 12.0)
            g = dict(m, fr=sn_r * sig1["r"], fz=sn_z * sig1["z"], fg=snr_drop * sig1["g"])
        else:
            raise ValueError(kind)
        gals.append(g)
    return gals


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["A", "B", "C", "all"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "row12_negflux.json"

    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
    else:
        results = {"census": None, "tests": {}}

    faint_fluxes = None
    if results["census"] is None or args.group in ("C", "all"):
        print("1. Running uncensored CLAUDS+HSC ELAIS-N1 census...", flush=True)
        census, faint_fluxes = run_clauds_census()
        results["census"] = census
        print(json.dumps(census["combos"]["r+g+z"], indent=2), flush=True)

    morphs = load_euclid_morphologies(n_max=8000, seed=20261231)
    n_workers = 2

    all_specs = {
        "A": [
            ("r_drop_rz_sn0", ("r", "z"), "r_drop_rz", 0.0, 1000, 1, False, 1001),
            ("r_drop_rz_sn05", ("r", "z"), "r_drop_rz", 0.5, 800, 1, False, 1002),
            ("r_drop_rz_sn10", ("r", "z"), "r_drop_rz", 1.0, 800, 1, False, 1003),
            ("r_drop_rz_sn20", ("r", "z"), "r_drop_rz", 2.0, 800, 1, False, 1004),
        ],
        "B": [
            ("r_drop_rgz_sn0", ("r", "g", "z"), "r_drop_rgz", 0.0, 1000, 1, False, 1005),
            ("r_drop_rgz_sn0_rot45", ("r", "g", "z"), "r_drop_rgz", 0.0, 1000, 2, False, 1005),
            ("r_drop_rgz_sn0_posprior", ("r", "g", "z"), "r_drop_rgz", 0.0, 1000, 1, True, 1005),
        ],
        "C": [
            ("g_drop_rgz_sn0", ("r", "g", "z"), "g_drop_rgz", 0.0, 1000, 1, False, 1006),
            ("g_drop_rgz_sn0_rot45", ("r", "g", "z"), "g_drop_rgz", 0.0, 1000, 2, False, 1006),
        ],
    }
    groups_to_run = ["A", "B", "C"] if args.group == "all" else [args.group]

    with Pool(processes=n_workers, initializer=_init_worker) as pool:
        for grp in groups_to_run:
            for name, bands, kind, sn_drop, n_gal, axis, pos_pr, seed in all_specs[grp]:
                ts = time.time()
                gals = make_dropout_sample(morphs, n_gal, kind, sn_drop, seed)
                tasks = [(gals[i], bands, axis, seed * 10000 + i, pos_pr) for i in range(n_gal)]
                pairs_list = pool.map(_worker_task, tasks, chunksize=25)
                scored = score_ensemble(pairs_list, bands, sn_cuts=(7.0, 10.0))
                results["tests"][name] = scored
                s7 = scored["sn7"]
                print(
                    f"  [{name}] ({time.time()-ts:.1f}s) SN>7: "
                    f"m_sp={s7['s2n_sp']['m_1e3']:+.2f}+/-{s7['s2n_sp']['m_err_1e3']:.2f}, "
                    f"m_sgn={s7['s2n_signed']['m_1e3']:+.2f}+/-{s7['s2n_signed']['m_err_1e3']:.2f}, "
                    f"dm(sp-sgn)={s7['dm_sp_minus_s2n_signed']['val_1e3']:+.2f}+/-{s7['dm_sp_minus_s2n_signed']['err_1e3']:.2f}, "
                    f"neg_any={s7['s2n_sp']['frac_neg_any']:.1%}, dn={s7['dn_frac_sp_over_s2n_signed']:+.2%}",
                    flush=True,
                )

            if grp == "C":
                ts = time.time()
                rng = np.random.default_rng(2026)
                m_pick = rng.choice(len(morphs), size=len(faint_fluxes), replace=False)
                pop_gals = [
                    dict(morphs[m_pick[i]], **faint_fluxes[i])
                    for i in range(len(faint_fluxes))
                ]
                tasks = [(pop_gals[i], ("r", "g", "z"), 1, 9000000 + i, False) for i in range(len(pop_gals))]
                pop_pairs = pool.map(_worker_task, tasks, chunksize=25)
                pop_all = score_ensemble(pop_pairs, ("r", "g", "z"), sn_cuts=(7.0, 10.0))
                lt_pairs = [pop_pairs[i] for i in range(len(pop_gals)) if pop_gals[i]["mag_r"] < 24.5]
                ge_pairs = [pop_pairs[i] for i in range(len(pop_gals)) if pop_gals[i]["mag_r"] >= 24.5]
                results["tests"]["elais_n1_faint_rgz_all"] = pop_all
                results["tests"]["elais_n1_faint_rgz_lt245"] = score_ensemble(lt_pairs, ("r", "g", "z"), sn_cuts=(7.0, 10.0))
                results["tests"]["elais_n1_faint_rgz_ge245"] = score_ensemble(ge_pairs, ("r", "g", "z"), sn_cuts=(7.0, 10.0))
                s7 = pop_all["sn7"]
                print(
                    f"  [elais_n1_faint_rgz_all] ({time.time()-ts:.1f}s) SN>7: "
                    f"m_sp={s7['s2n_sp']['m_1e3']:+.2f}+/-{s7['s2n_sp']['m_err_1e3']:.2f}, "
                    f"dm(sp-sgn)={s7['dm_sp_minus_s2n_signed']['val_1e3']:+.2f}+/-{s7['dm_sp_minus_s2n_signed']['err_1e3']:.2f}, "
                    f"neg_any={s7['s2n_sp']['frac_neg_any']:.2%}, dn={s7['dn_frac_sp_over_s2n_signed']:+.3%}",
                    flush=True,
                )

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Done group={args.group} in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
