"""Measure shear bias from unmasked faint stars (17.5 < r <= 20.5) with MegaCam extended PSF wings + uberseg.

Compares Narcissus's compact PSF (65x65 and 41x41 Moffat beta=3.4) against:
  - megacam_emp_smooth: empirical 19-exposure bright_stars.py theta^-2.39 halo (median halo=17.4, p90=27.1)
  - megacam_emp_full:   empirical halo + cardinal diffraction spikes (SPIKE_START=9-16 px)
  - megacam_racine:     Racine/Sandin/Duc fiducial A10=2e-5 arcsec^-2, beta=2.3 aureole (Run 4)
  - megacam_dusty:      3x dusty-mirror upper bound (A10=6e-5 arcsec^-2, beta=2.0)

Uses 2 cores max, pre-rendered GalSim Euclid Q1 galaxy stamps cleanly above the UNIONS selection
floor (eliminating discrete noiseless R_S quantization), exact post-metacal Voronoi uberseg masking
(plus no-uberseg control), 600-galaxy paired-noise (fixnoise=True) verification with full R_g + R_S,
seeing checks (0.55", 0.70", 0.90"), and cardinal vs diagonal diffraction-spike m1-m2 checks.
"""
from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import galsim
import ngmix
import numpy as np
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

PIX = 0.187          # arcsec / pixel (CFHT MegaCam)
STAMP = 51           # 51x51 = 9.54" ShapePipe UNIONS stamp
HALF = (STAMP - 1) // 2
ZP = 30.0            # ADU zero point
SIGMA_PIX = 2.0      # ADU / pix (UNIONS r-band depth, ~24.5 at 5-sigma)
SHEAR_STEP = 0.02    # +/- g1 (or g2) cosmic shear
MCAL_STEP = 0.01
MAX_WORKERS = 2      # respect epona 2-core scout limit

# Pure-numpy constants from src/narcissus/images/bright_stars.py (19 UNIONS r-band exposures)
UNIT = 1e-8
HALO_SLOPE = 2.39
SHELF, SHELF_SCALE = 1.15, 560.0
SPIKE, SPIKE_SLOPE, SPIKE_SCALE = 580.0, 1.36, 128.0
SPIKE_WIDTH, SPIKE_SPREAD = 2.82, 0.015
SPIKE_START = (9.0, 16.0)
HALO_MED = 17.4
HALO_P90 = 27.1

_CACHE: dict = {}


def _step(r: np.ndarray, lo: float, hi: float) -> np.ndarray:
    w = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def _spike_arm(along: np.ndarray, across: np.ndarray) -> np.ndarray:
    along = np.maximum(np.abs(along), 1.0)
    width = SPIKE_WIDTH + SPIKE_SPREAD * along
    line = SPIKE * (along / 100.0) ** (-SPIKE_SLOPE) / (1.0 + (along / SPIKE_SCALE) ** 2)
    return line * 2.0 / (np.pi * width) / (1.0 + (across / width) ** 2) ** 2


def load_euclid_galaxies(n_pairs: int = 60, seed: int = 20261226, clean_cut: bool = True) -> list[dict]:
    """Load stratified Euclid Q1 EDF-N galaxies in exact rot90 pairs.

    When clean_cut=True (noiseless ensemble), selects r in [21.0, 23.8] and hlr in [0.24", 1.0"]
    so 100% of galaxies sit cleanly inside UNIONS's S/N > 10 and 0.4 < T/T_PSF < 9 cuts across
    0.55"-0.90" seeing, eliminating discrete R_S quantization jumps.
    When clean_cut=False (noisy 600-galaxy ensemble), includes the full faint boundary down to r=24.4
    and hlr=0.14" to capture physical selection response R_S under noise.
    """
    t_morph = pq.read_table(
        "/Users/cm280186/data/public/euclid/q1/edfn_mer_morph.parquet",
        columns=["point_like_prob", "flux_r_ext_megacam_templfit",
                 "sersic_re", "sersic_q", "sersic_n"],
    )
    plp = t_morph["point_like_prob"].to_numpy()
    fr = t_morph["flux_r_ext_megacam_templfit"].to_numpy()
    rad = t_morph["sersic_re"].to_numpy()
    q = t_morph["sersic_q"].to_numpy()
    n_s = t_morph["sersic_n"].to_numpy()

    rmax = 23.8 if clean_cut else 24.4
    rmin_hl = 0.24 if clean_cut else 0.14
    rmax_hl = 0.95 if clean_cut else 1.15

    rows = []
    for i in range(len(plp)):
        if not (np.isfinite(plp[i]) and np.isfinite(fr[i]) and np.isfinite(rad[i]) and np.isfinite(q[i]) and np.isfinite(n_s[i])):
            continue
        if plp[i] > 0.2 or fr[i] <= 0:
            continue
        rmag = 23.9 - 2.5 * np.log10(fr[i])
        if not (21.0 <= rmag <= rmax):
            continue
        r_hl = float(rad[i])
        ba = float(q[i])
        ns = float(n_s[i])
        if not (rmin_hl <= r_hl <= rmax_hl and 0.30 <= ba <= 1.0 and 0.5 <= ns <= 4.0):
            continue
        rows.append((rmag, r_hl, ba, ns))

    rng = np.random.default_rng(seed)
    arr = np.array(rows)
    if clean_cut:
        edges = [21.0, 22.0, 22.6, 23.0, 23.4, 23.8]
        base_counts = [6, 10, 14, 15, 15]  # sums to 60 pairs
    else:
        edges = [21.0, 22.0, 22.7, 23.2, 23.6, 24.0, 24.4]
        base_counts = [4, 7, 10, 12, 14, 13]  # sums to 60 pairs
    scale = n_pairs // 60
    counts = [c * scale for c in base_counts]
    assert sum(counts) == n_pairs
    gals = []
    for (lo, hi), cnt in zip(zip(edges[:-1], edges[1:]), counts):
        sel = np.flatnonzero((arr[:, 0] >= lo) & (arr[:, 0] < hi))
        pick = rng.choice(sel, size=cnt, replace=False)
        for idx in pick:
            rmag, r_hl, ba, ns = arr[idx]
            pa = float(rng.uniform(0.0, np.pi))
            e_mag = (1.0 - ba) / (1.0 + ba)
            flux = 10.0 ** (-0.4 * (rmag - ZP))
            gals.append({"rmag": float(rmag), "flux": float(flux), "hlr": float(r_hl),
                         "n": float(ns), "e1": float(e_mag * np.cos(2 * pa)),
                         "e2": float(e_mag * np.sin(2 * pa))})
            gals.append({"rmag": float(rmag), "flux": float(flux), "hlr": float(r_hl),
                         "n": float(ns), "e1": float(-e_mag * np.cos(2 * pa)),
                         "e2": float(-e_mag * np.sin(2 * pa))})
    return gals


def prerender_stamps(gals: list[dict], fwhm: float, shear_axis: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-render (+g, -g) galaxy stamps and PSF stamp once."""
    psf = galsim.Moffat(beta=3.4, fwhm=fwhm)
    psf_im = psf.drawImage(nx=STAMP, ny=STAMP, scale=PIX).array.astype(np.float64)
    psf_im /= psf_im.sum()
    ims_p = np.empty((len(gals), STAMP, STAMP), dtype=np.float64)
    ims_m = np.empty((len(gals), STAMP, STAMP), dtype=np.float64)
    for i, g in enumerate(gals):
        base = galsim.Sersic(n=g["n"], half_light_radius=g["hlr"], flux=g["flux"]).shear(g1=g["e1"], g2=g["e2"])
        g1p, g2p = (+SHEAR_STEP, 0.0) if shear_axis == 1 else (0.0, +SHEAR_STEP)
        g1m, g2m = (-SHEAR_STEP, 0.0) if shear_axis == 1 else (0.0, -SHEAR_STEP)
        ims_p[i] = galsim.Convolve([base.shear(g1=g1p, g2=g2p), psf]).drawImage(nx=STAMP, ny=STAMP, scale=PIX).array
        ims_m[i] = galsim.Convolve([base.shear(g1=g1m, g2=g2m), psf]).drawImage(nx=STAMP, ny=STAMP, scale=PIX).array
    return psf_im, ims_p, ims_m


def _init_worker(cache: dict) -> None:
    global _CACHE
    _CACHE = cache


def star_wing_stamp(
    star_dx_as: float,
    star_dy_as: float,
    star_mag: float,
    model: str,
    fwhm: float = 0.70,
) -> np.ndarray:
    """Evaluate star light on the galaxy's 51x51 stamp [ADU / pixel]."""
    yy, xx = np.mgrid[-HALF : HALF + 1, -HALF : HALF + 1]
    dx_pix = xx - (star_dx_as / PIX)
    dy_pix = yy - (star_dy_as / PIX)
    r_pix = np.hypot(dx_pix, dy_pix)
    r_as = np.maximum(r_pix * PIX, 0.05)

    beta = 3.4
    alpha_as = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    moffat_per_pix = ((beta - 1.0) / (np.pi * alpha_as ** 2)) * (1.0 + (r_as / alpha_as) ** 2) ** (-beta) * (PIX ** 2)

    if model == "compact_65":
        in_box = (np.abs(dx_pix) <= 32.0) & (np.abs(dy_pix) <= 32.0)
        prof = np.where(in_box, moffat_per_pix, 0.0)
    elif model == "compact_41":
        in_box = (np.abs(dx_pix) <= 20.0) & (np.abs(dy_pix) <= 20.0)
        prof = np.where(in_box, moffat_per_pix, 0.0)
    elif model in ("megacam_emp_smooth", "megacam_emp_full", "megacam_emp_p90"):
        halo_amp = HALO_P90 if model == "megacam_emp_p90" else HALO_MED
        r_eff = np.hypot(r_pix, 5.0)
        halo_per_pix = UNIT * (halo_amp * (r_eff / 60.0) ** (-HALO_SLOPE) + SHELF * np.exp(-r_eff / SHELF_SCALE))
        prof = moffat_per_pix + halo_per_pix
        if model == "megacam_emp_full":
            cross = _spike_arm(dx_pix, dy_pix) + _spike_arm(dy_pix, dx_pix)
            prof = prof + UNIT * cross * _step(r_pix, *SPIKE_START)
        prof = prof / 1.015
    elif model == "megacam_racine":
        r_as_eff = np.hypot(r_as, 1.0)
        aureole_per_pix = (2.0e-5 * (r_as_eff / 10.0) ** (-2.3)) * (PIX ** 2)
        prof = (moffat_per_pix + aureole_per_pix) / 1.04
    elif model == "megacam_dusty":
        r_as_eff = np.hypot(r_as, 1.0)
        aureole_per_pix = (6.0e-5 * (r_as_eff / 10.0) ** (-2.0)) * (PIX ** 2)
        prof = (moffat_per_pix + aureole_per_pix) / 1.12
    else:
        raise ValueError(f"Unknown model: {model}")

    star_flux = 10.0 ** (-0.4 * (star_mag - ZP))
    return star_flux * prof


def uberseg_mask(star_dx_as: float, star_dy_as: float, use_uberseg: bool) -> np.ndarray:
    """Boolean mask (True = keep pixel) for ShapePipe Voronoi uberseg around a neighbour star."""
    if not use_uberseg:
        return np.ones((STAMP, STAMP), dtype=bool)
    yy, xx = np.mgrid[-HALF : HALF + 1, -HALF : HALF + 1]
    x_as = xx * PIX
    y_as = yy * PIX
    d_gal2 = x_as ** 2 + y_as ** 2
    d_star2 = (x_as - star_dx_as) ** 2 + (y_as - star_dy_as) ** 2
    return d_gal2 <= d_star2


def run_one_point(task: dict) -> dict:
    """Run ngmix v1.3.6 metacalibration for one grid point."""
    cache_key = task["cache_key"]
    psf_im, ims_p, ims_m = _CACHE[cache_key]
    model = task["model"]
    star_mag = task["star_mag"]
    theta = task["theta"]
    phi_deg = task["phi_deg"]
    use_uberseg = task["use_uberseg"]
    fwhm = task["fwhm"]
    noisy = task["noisy"]
    shear_axis = task["shear_axis"]
    seed = task.get("seed", 12345)

    n_gal = ims_p.shape[0]
    jac = ngmix.DiagonalJacobian(row=HALF, col=HALF, scale=PIX)
    psf_obs = ngmix.Observation(psf_im, jacobian=jac)

    if model == "isolated":
        star_im = np.zeros((STAMP, STAMP), dtype=np.float64)
        mask_ub = np.ones((STAMP, STAMP), dtype=bool)
    else:
        phi = np.deg2rad(phi_deg)
        sx = theta * np.cos(phi)
        sy = theta * np.sin(phi)
        star_im = star_wing_stamp(sx, sy, star_mag, model, fwhm=fwhm)
        mask_ub = uberseg_mask(sx, sy, use_uberseg)

    types = ["noshear", "1p", "1m"] if shear_axis == 1 else ["noshear", "2p", "2m"]
    tp, tm = ("1p", "1m") if shear_axis == 1 else ("2p", "2m")
    ax_idx = 0 if shear_axis == 1 else 1
    wt_base = np.full((STAMP, STAMP), 1.0 / (SIGMA_PIX ** 2), dtype=np.float64)
    noise_fields = _CACHE["noise_fields"] if noisy else None

    # Record per-galaxy arrays indexed by gal_id so rot90 pairs stay aligned!
    per_sign = {}
    for sign, ims in (("p", ims_p), ("m", ims_m)):
        e1_ns = np.full(n_gal, np.nan)
        e2_ns = np.full(n_gal, np.nan)
        e_p = np.full(n_gal, np.nan)
        e_m = np.full(n_gal, np.nan)
        sel_ns = np.zeros(n_gal, dtype=bool)
        sel_p = np.zeros(n_gal, dtype=bool)
        sel_m = np.zeros(n_gal, dtype=bool)
        ok_arr = np.zeros(n_gal, dtype=bool)

        for idx in range(n_gal):
            rng = np.random.RandomState(seed + idx * 97)
            im = ims[idx] + star_im
            if noisy:
                im = im + noise_fields[idx]
            obs = ngmix.Observation(im, weight=wt_base, jacobian=jac, psf=psf_obs)
            try:
                mcal = ngmix.metacal.get_all_metacal(
                    obs, psf="gauss", step=MCAL_STEP, fixnoise=noisy, rng=rng, types=types
                )
            except Exception:
                continue

            prior = ngmix.joint_prior.PriorSimpleSep(
                ngmix.priors.CenPrior(0.0, 0.0, PIX, PIX, rng=rng),
                ngmix.priors.GPriorBA(0.3, rng=rng),
                ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
                ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
            )

            fit_out = {}
            ok = True
            for k in types:
                mk = mcal[k]
                wk = np.where(mask_ub, mk.weight, 0.0)
                fobs = ngmix.Observation(mk.image, weight=wk, jacobian=mk.jacobian, psf=mk.psf)
                try:
                    b = ngmix.bootstrap.Bootstrapper(fobs)
                    b.fit_psfs("gauss", 0.25)
                    b.fit_max("gauss", {"lm_pars": {"maxfev": 500}}, prior=prior)
                    r = b.get_max_fitter().get_result()
                    tpsf = float(fobs.psf.meta["result"]["T"]) if "result" in fobs.psf.meta else 0.25
                    if r["flags"] != 0:
                        ok = False
                        break
                    fit_out[k] = (float(r["g"][0]), float(r["g"][1]), float(r["T"]), tpsf, float(r["s2n"]))
                except Exception:
                    ok = False
                    break
            if not ok:
                continue

            def passes(rec):
                return (rec[4] > 10.0) and (0.4 * rec[3] < rec[2] < 9.0 * rec[3])

            r_ns, r_p, r_m = fit_out["noshear"], fit_out[tp], fit_out[tm]
            e1_ns[idx] = r_ns[0]
            e2_ns[idx] = r_ns[1]
            e_p[idx] = r_p[ax_idx]
            e_m[idx] = r_m[ax_idx]
            sel_ns[idx] = passes(r_ns)
            sel_p[idx] = passes(r_p)
            sel_m[idx] = passes(r_m)
            ok_arr[idx] = True

        per_sign[sign] = {
            "e1_ns": e1_ns, "e2_ns": e2_ns, "e_p": e_p, "e_m": e_m,
            "sel_ns": sel_ns, "sel_p": sel_p, "sel_m": sel_m, "ok": ok_arr,
        }

    dp, dm = per_sign["p"], per_sign["m"]

    # 1. Fixed-pair R_g estimator (only pairs where BOTH members of rot90 pair pass in both +g and -g)
    # Zero discrete R_S quantization, exact shape-noise cancellation!
    pair_ok = (dp["sel_ns"][0::2] & dp["sel_ns"][1::2] & dm["sel_ns"][0::2] & dm["sel_ns"][1::2])
    n_pairs_ok = int(np.sum(pair_ok))
    if n_pairs_ok < 10:
        return {"key": task["key"], "failed": True, "n_pairs_ok": n_pairs_ok}

    ep_ax = dp["e1_ns"] if shear_axis == 1 else dp["e2_ns"]
    em_ax = dm["e1_ns"] if shear_axis == 1 else dm["e2_ns"]
    # Per-pair delta_e and R_g
    de_pair = 0.5 * ((0.5 * (ep_ax[0::2] + ep_ax[1::2])) - (0.5 * (em_ax[0::2] + em_ax[1::2])))[pair_ok]
    Rg_p = 0.5 * ((dp["e_p"][0::2] - dp["e_m"][0::2]) + (dp["e_p"][1::2] - dp["e_m"][1::2])) / (2.0 * MCAL_STEP)
    Rg_m = 0.5 * ((dm["e_p"][0::2] - dm["e_m"][0::2]) + (dm["e_p"][1::2] - dm["e_m"][1::2])) / (2.0 * MCAL_STEP)
    Rg_pair = 0.5 * (Rg_p + Rg_m)[pair_ok]

    Rg_mean = float(np.mean(Rg_pair))
    m_rg = float((np.mean(de_pair) / Rg_mean) / SHEAR_STEP - 1.0)
    # Pair-level standard error on m_rg
    m_pair_lin = (de_pair / Rg_mean) / SHEAR_STEP - 1.0
    m_rg_err = float(np.std(m_pair_lin, ddof=1) / np.sqrt(n_pairs_ok))

    # 2. Full R_g + R_S estimator (with selection response)
    sp_s, sm_s = dp["sel_ns"], dm["sel_ns"]
    Rg_full = 0.5 * (
        float(np.mean((dp["e_p"][sp_s] - dp["e_m"][sp_s]) / (2.0 * MCAL_STEP)))
        + float(np.mean((dm["e_p"][sm_s] - dm["e_m"][sm_s]) / (2.0 * MCAL_STEP)))
    )
    Rs_p = float((np.mean(ep_ax[dp["sel_p"]]) - np.mean(ep_ax[dp["sel_m"]])) / (2.0 * MCAL_STEP)) if (np.any(dp["sel_p"]) and np.any(dp["sel_m"])) else 0.0
    Rs_m = float((np.mean(em_ax[dm["sel_p"]]) - np.mean(em_ax[dm["sel_m"]])) / (2.0 * MCAL_STEP)) if (np.any(dm["sel_p"]) and np.any(dm["sel_m"])) else 0.0
    Rs_full = 0.5 * (Rs_p + Rs_m)
    R_tot = Rg_full + Rs_full
    g_full = 0.5 * (float(np.mean(ep_ax[sp_s])) - float(np.mean(em_ax[sm_s]))) / R_tot
    m_tot = float(g_full / SHEAR_STEP - 1.0)

    # Tangential & cross shear around star (from fixed pairs for clean zero-noise cancellation)
    e1_0_pair = 0.25 * (dp["e1_ns"][0::2] + dp["e1_ns"][1::2] + dm["e1_ns"][0::2] + dm["e1_ns"][1::2])[pair_ok]
    e2_0_pair = 0.25 * (dp["e2_ns"][0::2] + dp["e2_ns"][1::2] + dm["e2_ns"][0::2] + dm["e2_ns"][1::2])[pair_ok]
    g1_0 = float(np.mean(e1_0_pair) / Rg_mean)
    g2_0 = float(np.mean(e2_0_pair) / Rg_mean)
    phi = np.deg2rad(phi_deg)
    gt_pair = -(e1_0_pair * np.cos(2.0 * phi) + e2_0_pair * np.sin(2.0 * phi)) / Rg_mean
    gx_pair = -(-e1_0_pair * np.sin(2.0 * phi) + e2_0_pair * np.cos(2.0 * phi)) / Rg_mean

    return {
        "key": task["key"],
        "model": model, "star_mag": star_mag, "theta": theta, "phi_deg": phi_deg,
        "use_uberseg": use_uberseg, "fwhm": fwhm, "noisy": noisy, "shear_axis": shear_axis,
        "failed": False,
        "f_pass": float(0.5 * (np.sum(sp_s) + np.sum(sm_s)) / n_gal),
        "n_pairs_ok": n_pairs_ok,
        "m_rg": m_rg,
        "m_rg_err": m_rg_err,
        "m_tot": m_tot,
        "R_g": Rg_mean,
        "R_s": Rs_full,
        "R_tot": R_tot,
        "gamma_t": float(np.mean(gt_pair)),
        "gamma_t_err": float(np.std(gt_pair, ddof=1) / np.sqrt(n_pairs_ok)),
        "gamma_x": float(np.mean(gx_pair)),
        "gamma_x_err": float(np.std(gx_pair, ddof=1) / np.sqrt(n_pairs_ok)),
    }


def main():
    t0 = time.time()
    gals_60 = load_euclid_galaxies(n_pairs=60, seed=20261226, clean_cut=True)
    gals_300 = load_euclid_galaxies(n_pairs=300, seed=20261227, clean_cut=False)

    cache = {
        "n60_f0.70_g1": prerender_stamps(gals_60, 0.70, 1),
        "n60_f0.70_g2": prerender_stamps(gals_60, 0.70, 2),
        "n60_f0.55_g1": prerender_stamps(gals_60, 0.55, 1),
        "n60_f0.90_g1": prerender_stamps(gals_60, 0.90, 1),
        "n300_f0.70_g1": prerender_stamps(gals_300, 0.70, 1),
        "noise_fields": np.random.default_rng(20261226).normal(0.0, SIGMA_PIX, size=(len(gals_300), STAMP, STAMP)),
    }
    print(f"Pre-rendered all GalSim galaxy stamps in {time.time()-t0:.1f}s")

    tasks = []
    # 1. Isolated baselines
    for ck, fwhm, sax, noisy, kname in [
        ("n60_f0.70_g1", 0.70, 1, False, "iso_fwhm0.70"),
        ("n60_f0.70_g2", 0.70, 2, False, "iso_fwhm0.70_g2"),
        ("n60_f0.55_g1", 0.55, 1, False, "iso_fwhm0.55"),
        ("n60_f0.90_g1", 0.90, 1, False, "iso_fwhm0.90"),
        ("n300_f0.70_g1", 0.70, 1, True, "iso_noisy"),
    ]:
        tasks.append({"key": kname, "cache_key": ck, "model": "isolated",
                      "star_mag": 99.0, "theta": 99.0, "phi_deg": 0.0,
                      "use_uberseg": False, "fwhm": fwhm, "noisy": noisy, "shear_axis": sax})

    # 2. Main radial x magnitude grid with uberseg (4 mags covering 17.5-20.5, 8 separations 2"-12")
    thetas = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0]
    mags = [17.75, 18.25, 19.00, 20.00]
    for model in ("compact_65", "megacam_emp_smooth", "megacam_racine"):
        for mag in mags:
            for th in thetas:
                for phi_deg in (0.0, 45.0):
                    tasks.append({
                        "key": f"{model}_m{mag:.2f}_th{th:.1f}_phi{int(phi_deg)}_ub",
                        "cache_key": "n60_f0.70_g1", "model": model, "star_mag": mag,
                        "theta": th, "phi_deg": phi_deg, "use_uberseg": True,
                        "fwhm": 0.70, "noisy": False, "shear_axis": 1,
                    })

    # 3. Diffraction spikes (megacam_emp_full): phi = 0, 15, 45 for g1 + phi = 0, 45 for g2 (m1 - m2!)
    for mag, th_list in [(17.75, [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]),
                         (18.50, [2.5, 4.0, 6.0, 8.0])]:
        for th in th_list:
            for phi_deg, sax in ((0.0, 1), (15.0, 1), (45.0, 1), (0.0, 2), (45.0, 2)):
                tasks.append({
                    "key": f"megacam_emp_full_m{mag:.2f}_th{th:.1f}_phi{int(phi_deg)}_g{sax}_ub",
                    "cache_key": f"n60_f0.70_g{sax}", "model": "megacam_emp_full", "star_mag": mag,
                    "theta": th, "phi_deg": phi_deg, "use_uberseg": True,
                    "fwhm": 0.70, "noisy": False, "shear_axis": sax,
                })

    # 4. Compact 41x41 (survey-1 PSFEx), p90 halo, and 3x dusty upper bound at r_star = 17.75
    for model in ("compact_41", "megacam_emp_p90", "megacam_dusty"):
        for th in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
            for phi_deg in (0.0, 45.0):
                tasks.append({
                    "key": f"{model}_m17.75_th{th:.1f}_phi{int(phi_deg)}_ub",
                    "cache_key": "n60_f0.70_g1", "model": model, "star_mag": 17.75,
                    "theta": th, "phi_deg": phi_deg, "use_uberseg": True,
                    "fwhm": 0.70, "noisy": False, "shear_axis": 1,
                })

    # 5. No-uberseg control at r_star = 17.75
    for model in ("compact_65", "megacam_emp_smooth", "megacam_racine"):
        for th in (2.5, 3.0, 4.0, 5.0, 6.0):
            for phi_deg in (0.0, 45.0):
                tasks.append({
                    "key": f"{model}_m17.75_th{th:.1f}_phi{int(phi_deg)}_noub",
                    "cache_key": "n60_f0.70_g1", "model": model, "star_mag": 17.75,
                    "theta": th, "phi_deg": phi_deg, "use_uberseg": False,
                    "fwhm": 0.70, "noisy": False, "shear_axis": 1,
                })

    # 6. Seeing sensitivity (0.55" and 0.90") at r_star = 17.75
    for fwhm in (0.55, 0.90):
        for model in ("compact_65", "megacam_emp_smooth", "megacam_racine"):
            for th in (2.5, 4.0, 6.0):
                for phi_deg in (0.0, 45.0):
                    tasks.append({
                        "key": f"{model}_m17.75_th{th:.1f}_phi{int(phi_deg)}_fwhm{fwhm:.2f}_ub",
                        "cache_key": f"n60_f{fwhm:.2f}_g1", "model": model, "star_mag": 17.75,
                        "theta": th, "phi_deg": phi_deg, "use_uberseg": True,
                        "fwhm": fwhm, "noisy": False, "shear_axis": 1,
                    })

    # 7. Paired-noise (fixnoise=True) verification on 600 galaxies (full R_g + R_S!)
    for model in ("compact_65", "megacam_emp_smooth", "megacam_emp_full", "megacam_racine"):
        for th in (2.5, 4.0, 6.0):
            for phi_deg in (0.0, 45.0):
                tasks.append({
                    "key": f"noisy_{model}_m17.75_th{th:.1f}_phi{int(phi_deg)}_ub",
                    "cache_key": "n300_f0.70_g1", "model": model, "star_mag": 17.75,
                    "theta": th, "phi_deg": phi_deg, "use_uberseg": True,
                    "fwhm": 0.70, "noisy": True, "shear_axis": 1, "seed": 777,
                })

    print(f"Dispatching {len(tasks)} tasks across {MAX_WORKERS} workers...", flush=True)
    results = {}
    done = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=_init_worker, initargs=(cache,)) as ex:
        for res in ex.map(run_one_point, tasks):
            results[res["key"]] = res
            done += 1
            if done % 60 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} done ({time.time()-t0:.1f}s)", flush=True)

    out_path = Path("/Users/cm280186/Documents/work/narcissus-faint-star-aureoles/validation/results/faint_star_aureoles.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} results to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
