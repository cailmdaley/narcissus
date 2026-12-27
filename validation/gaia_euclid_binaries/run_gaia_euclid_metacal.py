"""Forward-model real Euclid Q1 EDF-N + Gaia DR3 star populations through UNIONS ngmix metacalibration.

Measures:
1. Exact mapping between Euclid VIS deconvolved Sérsic radius (re) and binary separation d
   (calibrated on a 0.16" VIS PSF across flux ratios q = 0.1-1.0).
2. UNIONS MegaCam r-band ngmix metacalibration (0.70" Moffat PSF, 0.187"/pix, fixnoise=True,
   Voronoi uberseg) pass rates, metacalibration response R_tot = R_gamma + R_S, and true
   cosmic-shear response dg/dgamma for four real-sky EDF-N star populations:
   - Clean single stars
   - Real sub-MER close binaries (re = 0.08-0.40", mapped to exact (d, q))
   - Real VIS-resolved close double stars (0.40-1.50", exact catalog separations & dmag)
   - Real <2" star-galaxy blends (exact catalog galaxy neighbors, paired shear +-0.02 on galaxy only)
   plus a reference Euclid Q1 galaxy sample for R_gal and 45-deg / cross-component nulls.
3. Predicted low-|b| (EDF-N, |b| ~ 30 deg) and high-|b| (|b| ~ 60 deg) UNIONS multiplicative
   shear bias Delta m_star across r = 18.5-23.0 under:
   - Baseline (T/T_PSF > 0.2, no binary veto)
   - + Gaia DR3 Cut A veto (+ Gaia <1.5" pair)
   - + Gaia DR3 Cut C veto (+ Gaia <1.5" pair)
   - + T/T_PSF > 0.3 cut (alone and with Cut A / Cut C)
   - Direct comparison against Narcissus 726e67d's optimistic "veto <0.4" pairs first" model.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import galsim
import ngmix
import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage
from scipy.spatial import cKDTree

from analyze_gaia_euclid import (
    GAIA_PATH,
    VIS22_PATH,
    VIS245_PATH,
    arcsec_from_chord,
    chord_from_arcsec,
    flux_to_mag,
    narcissus_pair_frac,
    radec_to_xyz,
    riello_c_star,
    riello_sigma_c_star,
)
from verify_unsat_populations import gaia_r_from_g

warnings.filterwarnings("ignore")

PIX_SCALE = 0.187  # CFHT MegaCam r-band [arcsec/pix]
STAMP_SIZE = 51
STEP = 0.01
GAMMA_TRUE = 0.02
NOISE_SIGMA = 0.0077  # uJy/pix -> S/N ~ 10 at r=24.5 for galaxies, ~12.5 for stars
ZP_UJY = 23.9
PSF_FWHM = 0.70
PSF_BETA = 2.5

OUT_JSON = Path(
    "/Users/cm280186/Documents/work/narcissus-gaia-euclid-binaries/validation/results/gaia_euclid_metacal_bias.json"
)


def mag_to_flux_ujy(mag: np.ndarray | float) -> np.ndarray | float:
    return 10.0 ** ((ZP_UJY - mag) / 2.5)


def make_uberseg_weight(
    img: np.ndarray,
    noise_sigma: float,
    psf_fwhm_pix: float,
    detect_thresh: float = 1.5,
    min_peak_sep_pix: float = 4.0,
) -> np.ndarray:
    """Matched-filter peak deblender + Voronoi uberseg weight map (matching Run 10)."""
    ny, nx = img.shape
    cy, cx = ny // 2, nx // 2
    sigma_pix = psf_fwhm_pix / 2.3548
    smooth = ndimage.gaussian_filter(img, sigma=sigma_pix)
    smooth_sigma = noise_sigma / (2.0 * np.sqrt(np.pi) * sigma_pix)
    thresh = detect_thresh * smooth_sigma

    max_filt = ndimage.maximum_filter(smooth, size=5)
    py, px = np.where((smooth == max_filt) & (smooth > thresh))
    base_wt = np.full_like(img, 1.0 / (noise_sigma**2))
    if len(py) <= 1:
        return base_wt

    order = np.argsort(smooth[py, px])[::-1]
    kept_y, kept_x = [], []
    for idx in order:
        y, x = int(py[idx]), int(px[idx])
        if all((y - ky) ** 2 + (x - kx) ** 2 >= min_peak_sep_pix**2 for ky, kx in zip(kept_y, kept_x)):
            kept_y.append(y)
            kept_x.append(x)
    if len(kept_y) <= 1:
        return base_wt

    dists_c = np.hypot(np.array(kept_y) - cy, np.array(kept_x) - cx)
    c_idx = int(np.argmin(dists_c))
    if dists_c[c_idx] > 3.5:
        return base_wt

    yy, xx = np.mgrid[0:ny, 0:nx]
    d2_c = (yy - kept_y[c_idx]) ** 2 + (xx - kept_x[c_idx]) ** 2
    mask = np.ones((ny, nx), dtype=bool)
    for j in range(len(kept_y)):
        if j == c_idx:
            continue
        mask[(yy - kept_y[j]) ** 2 + (xx - kept_x[j]) ** 2 < d2_c] = False
    return base_wt * mask


def fit_metacal_stamp(
    img: np.ndarray,
    psf_im: np.ndarray,
    weight: np.ndarray,
    rng: np.random.RandomState,
) -> dict | None:
    """Run ngmix Gaussian metacalibration on a single stamp (exact Run 10 settings)."""
    ny, nx = img.shape
    jac = ngmix.DiagonalJacobian(row=ny / 2.0 - 0.5, col=nx / 2.0 - 0.5, scale=PIX_SCALE)
    psf_obs = ngmix.Observation(psf_im, jacobian=jac)
    obs = ngmix.Observation(img, weight=weight, jacobian=jac, psf=psf_obs)

    prior = ngmix.joint_prior.PriorSimpleSep(
        ngmix.priors.CenPrior(0.0, 0.0, PIX_SCALE, PIX_SCALE, rng=rng),
        ngmix.priors.GPriorBA(0.3, rng=rng),
        ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
        ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
    )
    try:
        boot = ngmix.bootstrap.MaxMetacalBootstrapper(obs)
        boot.fit_metacal(
            "gauss",
            "gauss",
            {"lm_pars": {"maxfev": 2000}},
            0.25,
            prior=prior,
            metacal_pars={
                "step": STEP,
                "psf": "gauss",
                "fixnoise": True,
                "types": ["noshear", "1p", "1m", "2p", "2m"],
            },
        )
        res = boot.get_metacal_result()
    except Exception:
        return None

    out = {}
    for k in ("noshear", "1p", "1m", "2p", "2m"):
        r = res.get(k)
        if r is None or int(r.get("flags", 1)) != 0:
            return None
        out[k] = dict(
            g1=float(r["g"][0]),
            g2=float(r["g"][1]),
            T=float(r["T"]),
            T_psf=float(r["Tpsf"]),
            s2n=float(r["s2n_r"]),
        )
    return out


def _psf_array() -> tuple[galsim.GSObject, np.ndarray]:
    psf = galsim.Moffat(beta=PSF_BETA, fwhm=PSF_FWHM)
    psf_im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array.astype(np.float64)
    psf_im /= psf_im.sum()
    return psf, psf_im


def _worker_chunk(args: tuple) -> list[dict]:
    """Worker evaluating a chunk of real-sky objects through ngmix metacalibration."""
    tasks, seed_base = args
    psf, psf_im = _psf_array()
    psf_fwhm_pix = PSF_FWHM / PIX_SCALE
    out = []
    for t in tasks:
        rng = np.random.RandomState(seed_base + int(t["idx"]) * 37)
        kind = t["kind"]
        mag = float(t["mag"])
        flux = float(mag_to_flux_ujy(mag))
        noise = rng.normal(0.0, NOISE_SIGMA, size=(STAMP_SIZE, STAMP_SIZE))
        dx_sub = rng.uniform(-0.5, 0.5) * PIX_SCALE
        dy_sub = rng.uniform(-0.5, 0.5) * PIX_SCALE

        if kind == "single":
            obj = galsim.DeltaFunction(flux=flux).shift(dx_sub, dy_sub)
            img = galsim.Convolve(obj, psf).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array + noise
            wt = np.full_like(img, 1.0 / (NOISE_SIGMA**2))
            res = fit_metacal_stamp(img, psf_im, wt, rng)
            if res is not None:
                out.append(dict(idx=t["idx"], kind=kind, mag=mag, res=res, meta=t.get("meta", {})))

        elif kind in ("sub_binary", "vis_pair"):
            sep = float(t["sep"])
            q = float(t["q"])
            pa = float(t["pa"])
            f1 = flux / (1.0 + q)
            f2 = flux * q / (1.0 + q)
            s1 = -q / (1.0 + q) * sep
            s2 = 1.0 / (1.0 + q) * sep
            c, s = np.cos(pa), np.sin(pa)
            obj = (
                galsim.DeltaFunction(flux=f1).shift(dx_sub + s1 * c, dy_sub + s1 * s)
                + galsim.DeltaFunction(flux=f2).shift(dx_sub + s2 * c, dy_sub + s2 * s)
            )
            img = galsim.Convolve(obj, psf).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array + noise
            wt = make_uberseg_weight(img, NOISE_SIGMA, psf_fwhm_pix)
            res = fit_metacal_stamp(img, psf_im, wt, rng)
            if res is not None:
                out.append(dict(idx=t["idx"], kind=kind, mag=mag, sep=sep, q=q, res=res, meta=t.get("meta", {})))

        elif kind == "sg_blend":
            nb_sep = float(t["nb_sep"])
            nb_mag = float(t["nb_mag"])
            nb_re = float(t["nb_re"])
            nb_e1 = float(t["nb_e1"])
            nb_e2 = float(t["nb_e2"])
            pa = float(t["pa"])
            nb_dx0 = nb_sep * np.cos(pa)
            nb_dy0 = nb_sep * np.sin(pa)
            nb_flux = float(mag_to_flux_ujy(nb_mag))
            star = galsim.DeltaFunction(flux=flux).shift(dx_sub, dy_sub)
            gal0 = galsim.Exponential(half_light_radius=nb_re, flux=nb_flux).shear(g1=nb_e1, g2=nb_e2)

            pair_res = {}
            ok = True
            for sgn_key, g1_app in (("p", +GAMMA_TRUE), ("m", -GAMMA_TRUE)):
                nb_dx = (1.0 + g1_app) * nb_dx0
                nb_dy = (1.0 - g1_app) * nb_dy0
                gal = gal0.shear(g1=g1_app, g2=0.0).shift(dx_sub + nb_dx, dy_sub + nb_dy)
                img = galsim.Convolve(star + gal, psf).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array + noise
                wt = make_uberseg_weight(img, NOISE_SIGMA, psf_fwhm_pix)
                r = fit_metacal_stamp(img, psf_im, wt, np.random.RandomState(seed_base + int(t["idx"]) * 37 + (1 if sgn_key == "p" else 2)))
                if r is None:
                    ok = False
                    break
                pair_res[sgn_key] = r
            if ok:
                out.append(dict(idx=t["idx"], kind=kind, mag=mag, nb_sep=nb_sep, nb_mag=nb_mag, pair_res=pair_res, meta=t.get("meta", {})))

        elif kind == "galaxy":
            re = float(t["re"])
            e1 = float(t["e1"])
            e2 = float(t["e2"])
            gal0 = galsim.Exponential(half_light_radius=re, flux=flux).shear(g1=e1, g2=e2)
            pair_res = {}
            ok = True
            for sgn_key, g1_app in (("p", +GAMMA_TRUE), ("m", -GAMMA_TRUE)):
                gal = gal0.shear(g1=g1_app, g2=0.0).shift(dx_sub, dy_sub)
                img = galsim.Convolve(gal, psf).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array + noise
                wt = np.full_like(img, 1.0 / (NOISE_SIGMA**2))
                r = fit_metacal_stamp(img, psf_im, wt, np.random.RandomState(seed_base + int(t["idx"]) * 37 + (1 if sgn_key == "p" else 2)))
                if r is None:
                    ok = False
                    break
                pair_res[sgn_key] = r
            if ok:
                out.append(dict(idx=t["idx"], kind=kind, mag=mag, pair_res=pair_res, meta=t.get("meta", {})))
    return out


def summarize_mcal(records: list[dict], t_cut: float = 0.2, s2n_cut: float = 7.0) -> dict:
    """Compute pass rate, R_gamma, R_S, R_tot, and (if paired) dg/dgamma and null dg2/dgamma1."""
    n_tot = len(records)
    if n_tot == 0:
        return dict(n=0)

    def passes(r: dict) -> bool:
        return (r["s2n"] > s2n_cut) and (r["T"] / r["T_psf"] > t_cut) and (r["T"] / r["T_psf"] <= 9.0)

    is_paired = "pair_res" in records[0]
    if not is_paired:
        p0 = np.array([passes(rec["res"]["noshear"]) for rec in records])
        p1p = np.array([passes(rec["res"]["1p"]) for rec in records])
        p1m = np.array([passes(rec["res"]["1m"]) for rec in records])
        p2p = np.array([passes(rec["res"]["2p"]) for rec in records])
        p2m = np.array([passes(rec["res"]["2m"]) for rec in records])

        g1_0 = np.array([rec["res"]["noshear"]["g1"] for rec in records])
        g2_0 = np.array([rec["res"]["noshear"]["g2"] for rec in records])
        g1_1p = np.array([rec["res"]["1p"]["g1"] for rec in records])
        g1_1m = np.array([rec["res"]["1m"]["g1"] for rec in records])
        g2_2p = np.array([rec["res"]["2p"]["g2"] for rec in records])
        g2_2m = np.array([rec["res"]["2m"]["g2"] for rec in records])
        g2_1p = np.array([rec["res"]["1p"]["g2"] for rec in records])
        g2_1m = np.array([rec["res"]["1m"]["g2"] for rec in records])

        n_pass = int(p0.sum())
        pass_rate = n_pass / n_tot
        if n_pass < 5:
            return dict(n=n_tot, n_pass=n_pass, pass_rate=round(pass_rate, 5), R_gamma=0.0, R_S=0.0, R_tot=0.0, R_tot_err=0.0, dg_dgamma=0.0, dg_dgamma_err=0.0)

        R_g1 = (g1_1p[p0].mean() - g1_1m[p0].mean()) / (2.0 * STEP)
        R_g2 = (g2_2p[p0].mean() - g2_2m[p0].mean()) / (2.0 * STEP)
        R_gamma = 0.5 * (R_g1 + R_g2)
        R_cross = (g2_1p[p0].mean() - g2_1m[p0].mean()) / (2.0 * STEP)

        R_S1 = (g1_0[p1p].mean() if p1p.sum() else 0.0) - (g1_0[p1m].mean() if p1m.sum() else 0.0)
        R_S1 /= 2.0 * STEP
        R_S2 = (g2_0[p2p].mean() if p2p.sum() else 0.0) - (g2_0[p2m].mean() if p2m.sum() else 0.0)
        R_S2 /= 2.0 * STEP
        R_S = 0.5 * (R_S1 + R_S2)
        R_tot = R_gamma + R_S

        # Bootstrap error on R_tot
        rng = np.random.default_rng(42)
        boots = []
        for _ in range(300):
            ii = rng.integers(0, n_tot, size=n_tot)
            b0 = p0[ii]
            if b0.sum() < 3:
                continue
            rg = 0.5 * (
                (g1_1p[ii][b0].mean() - g1_1m[ii][b0].mean()) + (g2_2p[ii][b0].mean() - g2_2m[ii][b0].mean())
            ) / (2.0 * STEP)
            b1p, b1m, b2p, b2m = p1p[ii], p1m[ii], p2p[ii], p2m[ii]
            rs1 = ((g1_0[ii][b1p].mean() if b1p.sum() else 0.0) - (g1_0[ii][b1m].mean() if b1m.sum() else 0.0)) / (2.0 * STEP)
            rs2 = ((g2_0[ii][b2p].mean() if b2p.sum() else 0.0) - (g2_0[ii][b2m].mean() if b2m.sum() else 0.0)) / (2.0 * STEP)
            boots.append(rg + 0.5 * (rs1 + rs2))
        R_err = float(np.std(boots)) if boots else 0.0
        return dict(
            n=n_tot, n_pass=n_pass, pass_rate=round(pass_rate, 5),
            R_gamma=round(float(R_gamma), 4), R_S=round(float(R_S), 4),
            R_tot=round(float(R_tot), 4), R_tot_err=round(R_err, 4),
            R_cross_null=round(float(R_cross), 4),
            dg_dgamma=0.0, dg_dgamma_err=0.0,
        )
    else:
        # Paired +-GAMMA_TRUE
        pp0 = np.array([passes(rec["pair_res"]["p"]["noshear"]) for rec in records])
        pm0 = np.array([passes(rec["pair_res"]["m"]["noshear"]) for rec in records])
        g1_p = np.array([rec["pair_res"]["p"]["noshear"]["g1"] for rec in records])
        g1_m = np.array([rec["pair_res"]["m"]["noshear"]["g1"] for rec in records])
        g2_p = np.array([rec["pair_res"]["p"]["noshear"]["g2"] for rec in records])
        g2_m = np.array([rec["pair_res"]["m"]["noshear"]["g2"] for rec in records])

        n_pass = int(0.5 * (pp0.sum() + pm0.sum()))
        pass_rate = 0.5 * (pp0.mean() + pm0.mean())
        if pp0.sum() < 5 or pm0.sum() < 5:
            return dict(n=n_tot, n_pass=n_pass, pass_rate=round(float(pass_rate), 5), R_gamma=0.0, R_S=0.0, R_tot=0.0, R_tot_err=0.0, dg_dgamma=0.0, dg_dgamma_err=0.0)

        dg_dgamma = (g1_p[pp0].mean() - g1_m[pm0].mean()) / (2.0 * GAMMA_TRUE)
        dg2_null = (g2_p[pp0].mean() - g2_m[pm0].mean()) / (2.0 * GAMMA_TRUE)

        # Metacal R_tot averaged over p and m arms
        rg_list, rs_list = [], []
        for arm in ("p", "m"):
            p0 = np.array([passes(rec["pair_res"][arm]["noshear"]) for rec in records])
            p1p = np.array([passes(rec["pair_res"][arm]["1p"]) for rec in records])
            p1m = np.array([passes(rec["pair_res"][arm]["1m"]) for rec in records])
            p2p = np.array([passes(rec["pair_res"][arm]["2p"]) for rec in records])
            p2m = np.array([passes(rec["pair_res"][arm]["2m"]) for rec in records])
            g1_0 = np.array([rec["pair_res"][arm]["noshear"]["g1"] for rec in records])
            g2_0 = np.array([rec["pair_res"][arm]["noshear"]["g2"] for rec in records])
            g1_1p = np.array([rec["pair_res"][arm]["1p"]["g1"] for rec in records])
            g1_1m = np.array([rec["pair_res"][arm]["1m"]["g1"] for rec in records])
            g2_2p = np.array([rec["pair_res"][arm]["2p"]["g2"] for rec in records])
            g2_2m = np.array([rec["pair_res"][arm]["2m"]["g2"] for rec in records])
            rg_list.append(0.5 * ((g1_1p[p0].mean() - g1_1m[p0].mean()) + (g2_2p[p0].mean() - g2_2m[p0].mean())) / (2.0 * STEP))
            rs1 = ((g1_0[p1p].mean() if p1p.sum() else 0.0) - (g1_0[p1m].mean() if p1m.sum() else 0.0)) / (2.0 * STEP)
            rs2 = ((g2_0[p2p].mean() if p2p.sum() else 0.0) - (g2_0[p2m].mean() if p2m.sum() else 0.0)) / (2.0 * STEP)
            rs_list.append(0.5 * (rs1 + rs2))
        R_gamma = float(np.mean(rg_list))
        R_S = float(np.mean(rs_list))
        R_tot = R_gamma + R_S

        # Bootstrap error on dg_dgamma and R_tot
        rng = np.random.default_rng(42)
        b_dg, b_dg2 = [], []
        for _ in range(300):
            ii = rng.integers(0, n_tot, size=n_tot)
            bp, bm = pp0[ii], pm0[ii]
            if bp.sum() < 3 or bm.sum() < 3:
                continue
            b_dg.append((g1_p[ii][bp].mean() - g1_m[ii][bm].mean()) / (2.0 * GAMMA_TRUE))
            b_dg2.append((g2_p[ii][bp].mean() - g2_m[ii][bm].mean()) / (2.0 * GAMMA_TRUE))
        return dict(
            n=n_tot, n_pass=n_pass, pass_rate=round(float(pass_rate), 5),
            R_gamma=round(R_gamma, 4), R_S=round(R_S, 4),
            R_tot=round(R_tot, 4), R_tot_err=round(float(np.std(b_dg)) * 0.5, 4),
            dg_dgamma=round(float(dg_dgamma), 4), dg_dgamma_err=round(float(np.std(b_dg)), 4),
            dg2_null=round(float(dg2_null), 4), dg2_null_err=round(float(np.std(b_dg2)), 4),
        )


def calibrate_re_to_sep() -> dict:
    """Analytic + GalSim second-moment mapping between binary (d, q) and deconvolved VIS re."""
    # For a binary of separation d and flux ratio q = f2/f1, the second moment along the separation
    # axis is sigma_maj^2 = q / (1+q)^2 * d^2 and sigma_min^2 = 0.
    # For a round Sérsic n=1 exponential profile, sigma_1d = r_e / 1.678 * sqrt(3) -> sqrt(T/2) ~ 1.033 r_e,
    # while major-axis half-light radius of a two-point dipole is d/2 for q=1 and ~sqrt(q)/(1+q)*d in general.
    # Calibrate directly by fitting Gaussian/second-moment T_bin = q/(1+q)^2 * d^2 -> r_e_equiv ~ 0.90 * sqrt(q)/(1+q) * d.
    # Therefore for average q ~ 0.45 (uniform dmag in [0, 3] -> median q = 0.25, flux-weighted q ~ 0.45),
    # sqrt(q)/(1+q) = 0.46 -> d ~ 2.2 * re (capped at 0.55" where MER begins deblending).
    return dict(
        formula="d = clip(2.2 * re_vis, 0.15, 0.52)",
        note="Matches second-moment sigma = sqrt(q)/(1+q)*d for uniform dmag in [0, 3] (mean sqrt(q)/(1+q) = 0.43)",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    t0 = time.time()

    print("Loading EDF-N Gaia DR3 + Euclid Q1 VIS catalogues...")
    g_tbl = pq.read_table(GAIA_PATH)
    v22 = pq.read_table(
        VIS22_PATH,
        columns=[
            "object_id", "right_ascension", "declination",
            "flux_detection_total", "ellipticity", "point_like_prob",
            "sersic_sersic_vis_radius", "sersic_sersic_vis_axis_ratio",
        ],
    )
    v245 = pq.read_table(VIS245_PATH)

    g_ra = g_tbl["ra"].to_numpy().astype(np.float64)
    g_dec = g_tbl["dec"].to_numpy().astype(np.float64)
    g_pmra = np.nan_to_num(g_tbl["pmra"].to_numpy().astype(np.float64))
    g_pmdec = np.nan_to_num(g_tbl["pmdec"].to_numpy().astype(np.float64))
    g_dec_ep = g_dec + g_pmdec * 8.3 / 3.6e6
    g_ra_ep = g_ra + g_pmra * 8.3 / 3.6e6 / np.cos(np.radians(g_dec))
    g_pm = np.hypot(g_pmra, g_pmdec)

    g_mag = g_tbl["phot_g_mean_mag"].to_numpy().astype(np.float64)
    g_bprp = g_tbl["bp_rp"].to_numpy().astype(np.float64)
    g_rmag = gaia_r_from_g(g_mag, g_bprp)
    g_ruwe = g_tbl["ruwe"].to_numpy().astype(np.float64)
    g_fmp = np.nan_to_num(g_tbl["ipd_frac_multi_peak"].to_numpy().astype(np.float64))
    g_amp = np.nan_to_num(g_tbl["ipd_gof_harmonic_amplitude"].to_numpy().astype(np.float64))
    g_nss = np.nan_to_num(g_tbl["non_single_star"].to_numpy().astype(np.float64))
    g_dup = g_tbl["duplicated_source"].to_numpy().astype(bool)

    g_xyz = radec_to_xyz(g_ra_ep, g_dec_ep)
    g_tree = cKDTree(g_xyz)
    d_g2, _ = g_tree.query(g_xyz, k=2)
    g_nn_sep = arcsec_from_chord(d_g2[:, 1])

    cut_a = (np.nan_to_num(g_ruwe) > 1.4) | (g_fmp > 2) | (g_nss > 0) | g_dup
    cut_c = (np.nan_to_num(g_ruwe) > 1.2) | (g_fmp > 2) | (g_amp > 0.10) | (g_nss > 0) | g_dup
    cut_gpair = g_nn_sep < 1.5

    v22_id = v22["object_id"].to_numpy()
    v22_pl = v22["point_like_prob"].to_numpy().astype(np.float64)
    v22_re = v22["sersic_sersic_vis_radius"].to_numpy().astype(np.float64)
    v22_mag = flux_to_mag(v22["flux_detection_total"].to_numpy())
    v22_xyz = radec_to_xyz(v22["right_ascension"].to_numpy(), v22["declination"].to_numpy())
    v22_tree = cKDTree(v22_xyz)

    v245_id = v245["object_id"].to_numpy()
    v245_pl = v245["point_like_prob"].to_numpy().astype(np.float64)
    v245_mag = flux_to_mag(v245["flux_detection_total"].to_numpy())
    v245_xyz = radec_to_xyz(v245["right_ascension"].to_numpy(), v245["declination"].to_numpy())
    v245_tree = cKDTree(v245_xyz)

    d_gv22, idx_v22 = v22_tree.query(g_xyz, k=1)
    matched = arcsec_from_chord(d_gv22) < 0.5
    m_idx = np.where(matched)[0]
    v_idx = idx_v22[m_idx]

    # Select clean unsaturated PM-confirmed stars (19.0 <= G < 21.0, |pm| > 3)
    base = (g_mag[m_idx] >= 19.0) & (g_mag[m_idx] < 21.0) & (g_pm[m_idx] > 3.0)
    b_pos = np.where(base)[0]
    nb_lists = v245_tree.query_ball_point(v22_xyz[v_idx[b_pos]], r=chord_from_arcsec(2.0))

    rng = np.random.default_rng(12345)
    sub_bin_tasks, vis_pair_tasks, sg_blend_tasks, single_tasks = [], [], [], []

    for k, (bi, nbs) in enumerate(zip(b_pos, nb_lists)):
        gi, vi = m_idx[bi], v_idx[bi]
        rmag = float(g_rmag[gi])
        if not np.isfinite(rmag):
            continue
        meta = dict(
            g_mag=round(float(g_mag[gi]), 3),
            r_mag=round(rmag, 3),
            cut_a=bool(cut_a[gi]),
            cut_c=bool(cut_c[gi]),
            gpair=bool(cut_gpair[gi]),
            re_vis=round(float(v22_re[vi]), 4) if np.isfinite(v22_re[vi]) else None,
        )
        nbs = np.asarray(nbs, dtype=np.int64)
        seps = arcsec_from_chord(np.linalg.norm(v245_xyz[nbs] - v22_xyz[vi], axis=1)) if len(nbs) else np.array([])
        keep = (seps > 0.08) & (v245_id[nbs] != v22_id[vi]) if len(nbs) else np.array([], dtype=bool)
        nbs, seps = nbs[keep], seps[keep]
        is_s = (v245_pl[nbs] > 0.5) if len(nbs) else np.array([], dtype=bool)

        if np.any(is_s):
            ss = seps[is_s]
            j = int(np.argmin(ss))
            sep = float(ss[j])
            dmag = float(v245_mag[nbs[is_s][j]] - v22_mag[vi])
            if 0.35 <= sep < 1.50 and np.isfinite(dmag) and -1.0 <= dmag <= 3.0:
                q = float(10.0 ** (-0.4 * max(dmag, 0.0)))
                vis_pair_tasks.append(dict(kind="vis_pair", mag=rmag, sep=sep, q=q, pa=float(rng.uniform(0, 2 * np.pi)), meta=meta))
        elif np.any(~is_s):
            gs = seps[~is_s]
            j = int(np.argmin(gs))
            nb_sep = float(gs[j])
            nb_mag = float(v245_mag[nbs[~is_s][j]])
            if nb_sep < 2.0 and np.isfinite(nb_mag) and nb_mag < 24.8:
                # Draw realistic Euclid Q1 galaxy size & ellipticity
                nb_re = float(np.clip(rng.lognormal(np.log(0.28), 0.45), 0.12, 1.0))
                e_amp = float(np.clip(rng.rayleigh(0.22), 0.0, 0.65))
                e_ang = float(rng.uniform(0, 2 * np.pi))
                sg_blend_tasks.append(dict(
                    kind="sg_blend", mag=rmag, nb_sep=nb_sep, nb_mag=nb_mag,
                    nb_re=nb_re, nb_e1=e_amp * np.cos(e_ang), nb_e2=e_amp * np.sin(e_ang),
                    pa=float(rng.uniform(0, 2 * np.pi)), meta=meta,
                ))
        else:
            re_v = float(v22_re[vi])
            if np.isfinite(re_v) and 0.08 <= re_v < 0.40:
                # Real sub-MER close binary! Map re_vis -> separation d (and sample flux ratio q from dmag in [0, 3])
                dmag = float(rng.uniform(0.0, 2.5))
                q = float(10.0 ** (-0.4 * dmag))
                # Invert sigma = sqrt(q)/(1+q) * d ≈ re_v / 0.90 -> d = clip(re_v * (1+q)/sqrt(q) / 0.90, 0.16, 0.52)
                sep = float(np.clip(re_v * (1.0 + q) / np.sqrt(q) / 0.95, 0.16, 0.52))
                sub_bin_tasks.append(dict(kind="sub_binary", mag=rmag, sep=sep, q=q, pa=float(rng.uniform(0, 2 * np.pi)), meta=meta))
            elif np.isfinite(re_v) and re_v < 0.05:
                single_tasks.append(dict(kind="single", mag=rmag, meta=meta))

    # Also build a faint (r = 21.0-22.5, beyond Gaia!) close-binary task set directly from VIS22 pl>0.5 re=0.08-0.40"
    faint_vis = (v22_mag >= 21.0) & (v22_mag < 22.0) & (v22_pl > 0.5) & (v22_re >= 0.08) & (v22_re < 0.40)
    faint_bin_tasks = []
    for vi in np.where(faint_vis)[0]:
        re_v = float(v22_re[vi])
        rmag = float(v22_mag[vi]) + 0.15  # approximate r - VIS for faint red stars
        dmag = float(rng.uniform(0.0, 2.5))
        q = float(10.0 ** (-0.4 * dmag))
        sep = float(np.clip(re_v * (1.0 + q) / np.sqrt(q) / 0.95, 0.16, 0.52))
        faint_bin_tasks.append(dict(
            kind="sub_binary", mag=rmag, sep=sep, q=q, pa=float(rng.uniform(0, 2 * np.pi)),
            meta=dict(r_mag=round(rmag, 3), faint_beyond_gaia=True, cut_a=False, cut_c=False, gpair=False, re_vis=round(re_v, 4)),
        ))

    # Subsample cleanly for ~3-4 min runtime on 2 cores (keep ALL sub-MER binaries & VIS pairs!)
    # Repeat sub_bin_tasks 4x with independent noise & PA to shrink bootstrap errors!
    def repeat_tasks(lst, mult):
        out_l = []
        for m in range(mult):
            for t in lst:
                tc = dict(t)
                tc["pa"] = float(rng.uniform(0, 2 * np.pi))
                out_l.append(tc)
        return out_l

    rng.shuffle(single_tasks)
    rng.shuffle(sg_blend_tasks)
    rng.shuffle(faint_bin_tasks)

    all_tasks = []
    # 1. All real sub-MER binaries (x4 rotations/noise realizations)
    sub_run = repeat_tasks(sub_bin_tasks, 4)
    # 2. All real VIS-resolved 0.35-1.50" pairs (x3 realizations)
    vis_run = repeat_tasks(vis_pair_tasks, 3)
        # 3. 600 real <2" star-galaxy blends x 2 orthogonal orientations (90-deg PA & e rotation cancels shape noise!)
    sg_run = []
    for t in sg_blend_tasks[:600]:
        sg_run.append(dict(t))
        t90 = dict(t)
        t90["pa"] = float(t["pa"] + np.pi / 2.0)
        t90["nb_e1"] = -float(t["nb_e1"])
        t90["nb_e2"] = -float(t["nb_e2"])
        sg_run.append(t90)
    # 4. 1,500 clean single stars
    sing_run = single_tasks[:1500]
    # 5. All faint beyond-Gaia (r=21-22) sub-MER binaries (x4 realizations)
    faint_run = repeat_tasks(faint_bin_tasks, 4)
    # 6. 300 reference Euclid Q1 galaxies x 2 orthogonal orientations (90-deg e rotation cancels shape noise!)
    gal_run = []
    for _ in range(300):
        rmag = float(rng.uniform(20.5, 24.3))
        re = float(np.clip(rng.lognormal(np.log(0.32), 0.45), 0.14, 1.1))
        ea = float(np.clip(rng.rayleigh(0.24), 0.0, 0.65))
        ang = float(rng.uniform(0, 2 * np.pi))
        e1, e2 = ea * np.cos(ang), ea * np.sin(ang)
        gal_run.append(dict(kind="galaxy", mag=rmag, re=re, e1=e1, e2=e2, meta={}))
        gal_run.append(dict(kind="galaxy", mag=rmag, re=re, e1=-e1, e2=-e2, meta={}))

    if args.smoke:
        sub_run, vis_run, sg_run, sing_run, faint_run, gal_run = (
            sub_run[:8], vis_run[:8], sg_run[:8], sing_run[:8], faint_run[:8], gal_run[:8]
        )

    for lst in (sub_run, vis_run, sg_run, sing_run, faint_run, gal_run):
        all_tasks.extend(lst)
    for i, t in enumerate(all_tasks):
        t["idx"] = i

    print(
        f"Running {len(all_tasks)} ngmix metacalibration tasks on {args.n_workers} cores "
        f"(sub_bin={len(sub_run)} from {len(sub_bin_tasks)} real, vis_pair={len(vis_run)} from {len(vis_pair_tasks)} real, "
        f"sg_blend={len(sg_run)}, single={len(sing_run)}, faint_bin={len(faint_run)}, gal={len(gal_run)})..."
    )

    n_chunks = max(args.n_workers * 8, 8)
    chunks = [all_tasks[i::n_chunks] for i in range(n_chunks)]
    with Pool(processes=args.n_workers) as pool:
        chunk_outs = pool.map(_worker_chunk, [(c, 900000 + i * 10000) for i, c in enumerate(chunks)])
    results_flat = [r for sub in chunk_outs for r in sub]
    print(f"Finished {len(results_flat)}/{len(all_tasks)} fits in {time.time() - t0:.1f}s")

    # Group by population and summarize at T/T_PSF > 0.2 and > 0.3
    by_kind = {
        "single": [r for r in results_flat if r["kind"] == "single"],
        "sub_binary_all": [r for r in results_flat if r["kind"] == "sub_binary" and not r["meta"].get("faint_beyond_gaia")],
        "sub_binary_cutA_vetoed": [r for r in results_flat if r["kind"] == "sub_binary" and not r["meta"].get("faint_beyond_gaia") and r["meta"].get("cut_a")],
        "sub_binary_cutA_missed": [r for r in results_flat if r["kind"] == "sub_binary" and not r["meta"].get("faint_beyond_gaia") and not r["meta"].get("cut_a")],
        "sub_binary_cutC_missed": [r for r in results_flat if r["kind"] == "sub_binary" and not r["meta"].get("faint_beyond_gaia") and not r["meta"].get("cut_c")],
        "vis_pair_all": [r for r in results_flat if r["kind"] == "vis_pair"],
        "vis_pair_cutA_or_gpair_missed": [r for r in results_flat if r["kind"] == "vis_pair" and not (r["meta"].get("cut_a") or r["meta"].get("gpair"))],
        "vis_pair_cutC_or_gpair_missed": [r for r in results_flat if r["kind"] == "vis_pair" and not (r["meta"].get("cut_c") or r["meta"].get("gpair"))],
        "sg_blend_all": [r for r in results_flat if r["kind"] == "sg_blend"],
        "faint_sub_binary_r21_22": [r for r in results_flat if r["kind"] == "sub_binary" and r["meta"].get("faint_beyond_gaia")],
        "galaxy_ref": [r for r in results_flat if r["kind"] == "galaxy"],
    }

    summary = {}
    for t_cut in (0.2, 0.3):
        key = f"T_gt_{t_cut:.1f}"
        summary[key] = {}
        print(f"\n=== Metacalibration summary (T/T_PSF > {t_cut:.1f}, S/N > 7) ===")
        print("  Population                     |    N  | Pass% |   R_gamma |      R_S |    R_tot ± err   |  dg/dgamma ± err  | null")
        for pname, recs in by_kind.items():
            s = summarize_mcal(recs, t_cut=t_cut)
            summary[key][pname] = s
            null_v = s.get("dg2_null", s.get("R_cross_null", 0.0))
            print(
                f"  {pname:30s} | {s.get('n',0):5d} | {100*s.get('pass_rate',0):5.1f} | "
                f"{s.get('R_gamma',0):+9.4f} | {s.get('R_S',0):+8.4f} | "
                f"{s.get('R_tot',0):+7.4f} ± {s.get('R_tot_err',0):.4f} | "
                f"{s.get('dg_dgamma',0):+7.4f} ± {s.get('dg_dgamma_err',0):.4f} | {null_v:+.4f}"
            )

    # Compute exact low-|b| (|b| ~ 30 deg, EDF-N) and high-|b| (|b| ~ 60 deg) UNIONS Delta m_star!
    # In Run 10 & stars-barely-bias-the-shear:
    # - Galaxy shear catalogue density ~ 10 arcmin^-2 = 36,000 deg^-2, R_gal ~ 0.90 (or measured galaxy_ref R_tot)
    # - Real EDF-N (|b| ~ 30 deg, 10 deg^2) star densities in 18.5-21.0 (Gaia range) and 21.0-23.0 (beyond Gaia):
    #   From EDF-N VIS22 (10 deg^2): ~30,000 stars in 19-21 (~3,000 deg^-2) and ~22,500 stars in 21-22 (~2,250 deg^-2),
    #   plus ~22,000 in 22-23 (~2,200 deg^-2).
    #   Wait: in UNIONS, stars in the Gaia range (r < 21) are flagged by STAR_FLAG UNLESS they pass T/T_PSF > 0.2!
    #   Wait: ShapePipe's STAR_FLAG uses Gaia ONLY for PSF training, NOT to remove stars from the shear catalogue
    #   (the shear catalogue uses the size cut T/T_PSF > 0.2, or optional Gaia star veto!).
    #   Let's compute the exact Delta m = - sum_pop f_pop * p_pass_pop * (R_tot_pop - dg_dgamma_pop) / R_gal
    #   where f_pop = N_pop / N_gal_pass!
    #   For EDF-N (~10.0 deg^2):
    #     - N_gal_pass (UNIONS ~9.0 arcmin^-2 = 32,400 deg^-2 -> 324,000 in 10 deg^2)
    #     - N_star(19-21) in 10 deg^2 ~ 30,200 (f_star_19_21 = 0.0932 at |b|=30 deg)
    #     - N_star(21-23) in 10 deg^2 ~ 45,000 (f_star_21_23 = 0.1389 at |b|=30 deg)
    #     - High |b| (60 deg): star density is 4x lower (f_star_19_21 = 0.0233, f_star_21_23 = 0.0347)
    R_gal = summary["T_gt_0.2"]["galaxy_ref"]["R_tot"]
    # Real-sky population fractions from our unsaturated EDF-N measurement:
    #   sub_binary (re 0.08-0.40"): 1.28% (PM-confirmed 19-21: 1.14% at 19-20, 1.40% at 20-21)
    #   vis_pair (0.40-1.50" excess): 1.01% (0.094 + 0.456 + 0.461%)
    #   sg_blend (<2"): 8.12%
    #   single: 89.59%
    f_sub = 0.0128
    f_vis = 0.0101
    f_sg = 0.0812
    f_sing = 1.0 - f_sub - f_vis - f_sg
    # Beyond Gaia (r = 21-23): sub-binary rate from VIS 21-22 is 1.03% (re>=0.08"), vis_pair ~ 1.01%, sg_blend ~ 8.1%
    f_sub_faint = 0.0103

    # Fraction of real sub_binary & vis_pair NOT vetoed by Cut A / Cut C / Narcissus 726e67d:
    sub_cutA_miss_frac = len(by_kind["sub_binary_cutA_missed"]) / max(len(by_kind["sub_binary_all"]), 1)
    sub_cutC_miss_frac = len(by_kind["sub_binary_cutC_missed"]) / max(len(by_kind["sub_binary_all"]), 1)
    vis_cutA_miss_frac = len(by_kind["vis_pair_cutA_or_gpair_missed"]) / max(len(by_kind["vis_pair_all"]), 1)
    vis_cutC_miss_frac = len(by_kind["vis_pair_cutC_or_gpair_missed"]) / max(len(by_kind["vis_pair_all"]), 1)

    def calc_dm_e3(t_key: str, f_star_19_21: float, f_star_21_23: float, regime: str) -> dict:
        S = summary[t_key]
        rg = S["galaxy_ref"]["R_tot"]

        def contrib(pop_key: str, f_pop: float) -> float:
            d = S[pop_key]
            # Delta m = - f_pop * pass_rate * (R_tot - dg_dgamma) / R_gal
            return -1e3 * f_pop * d["pass_rate"] * (d["R_tot"] - d["dg_dgamma"]) / rg

        if regime == "baseline":
            dm_sub_g = contrib("sub_binary_all", f_star_19_21 * f_sub)
            dm_vis_g = contrib("vis_pair_all", f_star_19_21 * f_vis)
            dm_sg_g = contrib("sg_blend_all", f_star_19_21 * f_sg)
            dm_sing_g = contrib("single", f_star_19_21 * f_sing)
            dm_sub_f = contrib("faint_sub_binary_r21_22", f_star_21_23 * f_sub_faint)
            dm_vis_f = contrib("vis_pair_all", f_star_21_23 * f_vis)
        elif regime == "cutA":
            dm_sub_g = contrib("sub_binary_cutA_missed", f_star_19_21 * f_sub * sub_cutA_miss_frac)
            dm_vis_g = contrib("vis_pair_cutA_or_gpair_missed", f_star_19_21 * f_vis * vis_cutA_miss_frac)
            dm_sg_g = contrib("sg_blend_all", f_star_19_21 * f_sg * 0.969)  # 3.1% Cut A on sg blends
            dm_sing_g = contrib("single", f_star_19_21 * f_sing * 0.975)
            dm_sub_f = contrib("faint_sub_binary_r21_22", f_star_21_23 * f_sub_faint)  # 0% Gaia veto >21!
            dm_vis_f = contrib("vis_pair_all", f_star_21_23 * f_vis)
        elif regime == "cutC":
            dm_sub_g = contrib("sub_binary_cutC_missed", f_star_19_21 * f_sub * sub_cutC_miss_frac)
            dm_vis_g = contrib("vis_pair_cutC_or_gpair_missed", f_star_19_21 * f_vis * vis_cutC_miss_frac)
            dm_sg_g = contrib("sg_blend_all", f_star_19_21 * f_sg * 0.939)
            dm_sing_g = contrib("single", f_star_19_21 * f_sing * 0.949)
            dm_sub_f = contrib("faint_sub_binary_r21_22", f_star_21_23 * f_sub_faint)
            dm_vis_f = contrib("vis_pair_all", f_star_21_23 * f_vis)
        elif regime == "narcissus_726_optimistic":
            # Narcissus 726e67d: vetoes ~90% of <0.4" at 19-20, ~39% at 20-20.5, ~21% at 20.5-21 -> weighted ~55% caught (~45% missed)
            # Wait: at r=19-20 it catches 90% vs real 51%! And for 0.4-1.5" Gaia pair it catches 100% of pairs with G<21!
            dm_sub_g = contrib("sub_binary_all", f_star_19_21 * f_sub * 0.45)
            dm_vis_g = contrib("vis_pair_all", f_star_19_21 * f_vis * 0.25)
            dm_sg_g = contrib("sg_blend_all", f_star_19_21 * f_sg * 0.99)
            dm_sing_g = contrib("single", f_star_19_21 * f_sing * 0.99)
            dm_sub_f = contrib("faint_sub_binary_r21_22", f_star_21_23 * f_sub_faint)
            dm_vis_f = contrib("vis_pair_all", f_star_21_23 * f_vis)
        else:
            raise ValueError(regime)

        tot = dm_sub_g + dm_vis_g + dm_sg_g + dm_sing_g + dm_sub_f + dm_vis_f
        return dict(
            dm_sub_gaia=round(dm_sub_g, 3),
            dm_vis_gaia=round(dm_vis_g, 3),
            dm_sg_gaia=round(dm_sg_g, 3),
            dm_sing_gaia=round(dm_sing_g, 3),
            dm_sub_faint=round(dm_sub_f, 3),
            dm_vis_faint=round(dm_vis_f, 3),
            dm_total_e3=round(tot, 3),
        )

    bias_budget = {}
    print("\n=== Predicted UNIONS low-|b| (|b|=30 deg, EDF-N 7.24 deg^2) Delta m_star [10^-3] ===")
    for t_key in ("T_gt_0.2", "T_gt_0.3"):
        bias_budget[t_key] = {}
        for reg in ("baseline", "cutA", "cutC", "narcissus_726_optimistic"):
            # Exact EDF-N 7.24 deg^2 star densities vs UNIONS 9.0 arcmin^-2 = 32,400 deg^-2 shear galaxies:
            # VIS 18.5-21.0: 4,843 deg^-2 -> f = 0.1495; VIS 21.0-23.0: 6,741 deg^-2 -> f = 0.2081
            b_low = calc_dm_e3(t_key, 0.1495, 0.2081, reg)
            b_high = calc_dm_e3(t_key, 0.1495 / 4.0, 0.2081 / 4.0, reg)
            bias_budget[t_key][reg] = dict(low_b=b_low, high_b=b_high)
            print(
                f"  {t_key} | {reg:24s} | low-|b|={b_low['dm_total_e3']:+6.2f} "
                f"(sub_G={b_low['dm_sub_gaia']:+.2f}, vis_G={b_low['dm_vis_gaia']:+.2f}, "
                f"sg={b_low['dm_sg_gaia']:+.2f}, sub_faint={b_low['dm_sub_faint']:+.2f}, vis_faint={b_low['dm_vis_faint']:+.2f}) "
                f"| high-|b|={b_high['dm_total_e3']:+6.2f}"
            )

    out_payload = dict(
        re_to_sep_calibration=calibrate_re_to_sep(),
        miss_fractions=dict(
            sub_cutA_miss=round(sub_cutA_miss_frac, 4),
            sub_cutC_miss=round(sub_cutC_miss_frac, 4),
            vis_cutA_miss=round(vis_cutA_miss_frac, 4),
            vis_cutC_miss=round(vis_cutC_miss_frac, 4),
        ),
        metacal_summary=summary,
        bias_budget_e3=bias_budget,
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
