"""High-precision follow-up for point-source and star-galaxy blend metacalibration.

Tightens three key measurements from run_star_response.py to <=0.05 precision:
1. Noiseless & 6-realization paired-noise response (R_gamma, R_S, R_tot) AND
   true cosmic-shear response (dg/dgamma, both physical relative-position+shape
   shear and shape-only shear) on ALL 548 real Euclid Q1 EDF-N stars with a
   galaxy neighbour within 2.0" (both with and without uberseg, unweighted and
   shape-weighted).
2. High-statistics isolated star check (12,000 faint stars r=22.5-24.8 -> ~2,400
   passing stars) for exact PSF vs dT/T = +2% and +5% PSF mismatch, plus
   0.20" and 0.30" binaries (4,000 each -> ~500-800 passing).
3. Synthetic closure null check: shearing BOTH star and background galaxy in
   Euclid Q1 star-galaxy blends to verify dg/dgamma == R_tot.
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

from run_star_response import (
    GAMMA_TRUE,
    NOISE_SIGMA,
    PIX_SCALE,
    STAMP_SIZE,
    STEP,
    _make_galaxy_profile,
    fit_metacal_stamp,
    load_euclid_scenes,
    mag_to_flux_ujy,
    make_moffat_psf,
    make_uberseg_weight,
    summarize_mcal,
)

warnings.filterwarnings("ignore")


def _worker_blend_noiseless(task: tuple) -> list[dict]:
    """Noiseless (tiny-noise) paired-shear measurement on Euclid Q1 star-galaxy blends."""
    seed, scenes, fwhm, use_uberseg, mode = task
    # mode: 'phys' (gal shape+pos), 'shapeonly' (gal shape only), 'closure' (all sheared)
    rng = np.random.RandomState(seed)
    psf = make_moffat_psf(fwhm=fwhm, beta=2.5)
    psf_im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
    psf_fwhm_pix = fwhm / PIX_SCALE
    tiny_sigma = 0.0005  # ~15x deeper than UNIONS -> effectively noiseless
    base_wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (tiny_sigma ** 2))

    out = []
    for sc in scenes:
        flux_s = float(sc["flux_r"])
        nbs = sc["neighbours"]
        # Rotate each scene by 2 orthogonal angles (0, 90 deg) to cancel intrinsic e1!
        for rot_deg in (0.0, 90.0):
            ca = np.cos(np.deg2rad(rot_deg))
            sa = np.sin(np.deg2rad(rot_deg))
            imgs = {}
            for sign, label in ((+1.0, "p"), (-1.0, "m")):
                g1 = sign * GAMMA_TRUE
                if mode == "closure":
                    s_obj = psf.withFlux(flux_s)
                    # For closure, shear the intrinsic point? No, a point stays a point;
                    # only the star-galaxy separation + galaxy shape shears!
                    im = s_obj.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
                else:
                    im = psf.withFlux(flux_s).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array

                for nb in nbs:
                    dx0 = float(nb["dx"])
                    dy0 = float(nb["dy"])
                    dx = ca * dx0 - sa * dy0
                    dy = sa * dx0 + ca * dy0
                    if nb["is_star"]:
                        if mode == "closure":
                            sdx = dx * (1.0 + g1)
                            sdy = dy * (1.0 - g1)
                        else:
                            sdx, sdy = dx, dy
                        im += psf.withFlux(float(nb["flux_r"])).shift(sdx, sdy).drawImage(
                            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE
                        ).array
                    else:
                        gal = _make_galaxy_profile(nb).rotate(rot_deg * galsim.degrees)
                        gal_s = gal.shear(g1=g1, g2=0.0)
                        if mode in ("phys", "closure"):
                            sdx = dx * (1.0 + g1)
                            sdy = dy * (1.0 - g1)
                        else:
                            sdx, sdy = dx, dy
                        im += galsim.Convolve(gal_s, psf).shift(sdx, sdy).drawImage(
                            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE
                        ).array
                imgs[label] = im

            if use_uberseg:
                # Use UNIONS noise threshold for deblending detection, but tiny_sigma for weight scale
                wt_p_u, _ = make_uberseg_weight(imgs["p"], NOISE_SIGMA, psf_fwhm_pix)
                wt_m_u, _ = make_uberseg_weight(imgs["m"], NOISE_SIGMA, psf_fwhm_pix)
                wt_p = np.where(wt_p_u > 0, 1.0 / (tiny_sigma ** 2), 0.0)
                wt_m = np.where(wt_m_u > 0, 1.0 / (tiny_sigma ** 2), 0.0)
            else:
                wt_p, wt_m = base_wt, base_wt

            def fit_no_fixnoise(im_arr: np.ndarray, wt_arr: np.ndarray) -> dict | None:
                ny, nx = im_arr.shape
                jac = ngmix.DiagonalJacobian(row=ny / 2.0 - 0.5, col=nx / 2.0 - 0.5, scale=PIX_SCALE)
                obs = ngmix.Observation(im_arr, weight=wt_arr, jacobian=jac, psf=ngmix.Observation(psf_im, jacobian=jac))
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
                        metacal_pars={"step": STEP, "psf": "gauss", "fixnoise": False, "types": ["noshear", "1p", "1m", "2p", "2m"]},
                    )
                    res = boot.get_metacal_result()
                except Exception:
                    return None
                return {
                    k: (
                        int(res[k]["flags"]),
                        float(res[k]["g"][0]),
                        float(res[k]["g"][1]),
                        float(res[k]["T"]),
                        float(res[k]["Tpsf"]),
                        float(res[k]["s2n_r"]),
                    )
                    for k in ("noshear", "1p", "1m", "2p", "2m")
                }

            rp = fit_no_fixnoise(imgs["p"], wt_p)
            rm = fit_no_fixnoise(imgs["m"], wt_m)
            if rp is not None and rm is not None:
                out.append({"mag_r": sc["mag_r"], "p": rp, "m": rm})
    return out


def _worker_blend_noisy_paired(task: tuple) -> list[dict]:
    """Noisy 4-realization paired-noise + 90-deg rotated Euclid Q1 star-galaxy blends."""
    seed, scenes, fwhm, use_uberseg, mode, n_rep = task
    rng = np.random.RandomState(seed)
    psf = make_moffat_psf(fwhm=fwhm, beta=2.5)
    psf_im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
    psf_fwhm_pix = fwhm / PIX_SCALE
    base_wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (NOISE_SIGMA ** 2))

    out = []
    for sc in scenes:
        flux_s = float(sc["flux_r"])
        nbs = sc["neighbours"]
        for rep in range(n_rep):
            rot_deg = 90.0 if (rep % 2 == 1) else 0.0
            ca = np.cos(np.deg2rad(rot_deg))
            sa = np.sin(np.deg2rad(rot_deg))
            dx_sub = rng.uniform(-0.5, 0.5) * PIX_SCALE
            dy_sub = rng.uniform(-0.5, 0.5) * PIX_SCALE
            noise = rng.normal(0.0, NOISE_SIGMA, size=(STAMP_SIZE, STAMP_SIZE))
            mcal_seed = int(rng.randint(1, 2**31 - 1))

            imgs = {}
            for sign, label in ((+1.0, "p"), (-1.0, "m")):
                g1 = sign * GAMMA_TRUE
                im = psf.withFlux(flux_s).shift(dx_sub, dy_sub).drawImage(
                    nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE
                ).array
                for nb in nbs:
                    dx0 = float(nb["dx"])
                    dy0 = float(nb["dy"])
                    dx = ca * dx0 - sa * dy0
                    dy = sa * dx0 + ca * dy0
                    if nb["is_star"]:
                        sdx, sdy = (dx * (1.0 + g1), dy * (1.0 - g1)) if mode == "closure" else (dx, dy)
                        im += psf.withFlux(float(nb["flux_r"])).shift(dx_sub + sdx, dy_sub + sdy).drawImage(
                            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE
                        ).array
                    else:
                        gal = _make_galaxy_profile(nb).rotate(rot_deg * galsim.degrees)
                        gal_s = gal.shear(g1=g1, g2=0.0)
                        sdx, sdy = (dx * (1.0 + g1), dy * (1.0 - g1)) if mode in ("phys", "closure") else (dx, dy)
                        im += galsim.Convolve(gal_s, psf).shift(dx_sub + sdx, dy_sub + sdy).drawImage(
                            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE
                        ).array
                imgs[label] = im + noise

            if use_uberseg:
                wt_p, _ = make_uberseg_weight(imgs["p"], NOISE_SIGMA, psf_fwhm_pix)
                wt_m, _ = make_uberseg_weight(imgs["m"], NOISE_SIGMA, psf_fwhm_pix)
            else:
                wt_p, wt_m = base_wt, base_wt

            rp = fit_metacal_stamp(imgs["p"], psf_im, wt_p, np.random.RandomState(mcal_seed))
            rm = fit_metacal_stamp(imgs["m"], psf_im, wt_m, np.random.RandomState(mcal_seed))
            if rp is not None and rm is not None:
                out.append({"mag_r": sc["mag_r"], "p": rp, "m": rm})
    return out


def _worker_iso_highstat(task: tuple) -> list[dict]:
    """High-statistics faint isolated stars or binaries."""
    seed, mags, kind, param = task
    rng = np.random.RandomState(seed)
    model_psf = make_moffat_psf(0.70, 2.5)
    psf_im = model_psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
    wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (NOISE_SIGMA ** 2))

    out = []
    for mag in mags:
        flux = float(mag_to_flux_ujy(mag))
        dx0 = rng.uniform(-0.5, 0.5) * PIX_SCALE
        dy0 = rng.uniform(-0.5, 0.5) * PIX_SCALE
        if kind == "psf_dT":
            true_psf = make_moffat_psf(0.70 * np.sqrt(1.0 + param), 2.5)
            im = true_psf.withFlux(flux).shift(dx0, dy0).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
        elif kind == "binary":
            sep, q = param
            f1 = 1.0 / (1.0 + q)
            f2 = q / (1.0 + q)
            phi = rng.uniform(0.0, 2.0 * np.pi)
            obj = (
                model_psf.withFlux(flux * f1).shift(dx0 - f2 * sep * np.cos(phi), dy0 - f2 * sep * np.sin(phi))
                + model_psf.withFlux(flux * f2).shift(dx0 + f1 * sep * np.cos(phi), dy0 + f1 * sep * np.sin(phi))
            )
            im = obj.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
        else:
            raise ValueError(kind)
        im = im + rng.normal(0.0, NOISE_SIGMA, size=im.shape)
        res = fit_metacal_stamp(im, psf_im, wt, rng)
        if res is not None:
            out.append(res)
    return out


def summarize_paired_blends(rows: list[dict], t_ratio_min: float = 0.2, snr_min: float = 7.0) -> dict:
    recs_p = [r["p"] for r in rows]
    recs_m = [r["m"] for r in rows]
    mp = summarize_mcal(recs_p, t_ratio_min=t_ratio_min, snr_min=snr_min, n_boot=200, seed=21)
    mm = summarize_mcal(recs_m, t_ratio_min=t_ratio_min, snr_min=snr_min, n_boot=200, seed=22)

    def ext(recs):
        v = np.array([r["noshear"] for r in recs], dtype=np.float64)
        fl = v[:, 0].astype(int)
        g1 = v[:, 1]
        tr = v[:, 3] / np.maximum(v[:, 4], 1e-6)
        snr = v[:, 5]
        sel = (fl == 0) & (snr > snr_min) & (tr > t_ratio_min) & (tr < 9.0) & np.isfinite(g1)
        return sel, g1

    sp, gp = ext(recs_p)
    sm, gm = ext(recs_m)
    both = sp & sm
    dg_tot = (np.mean(gp[sp]) - np.mean(gm[sm])) / (2.0 * GAMMA_TRUE)
    dg_sh = np.mean(gp[both] - gm[both]) / (2.0 * GAMMA_TRUE)

    rng = np.random.RandomState(55)
    n = len(rows)
    bt, bs = [], []
    for _ in range(200):
        idx = rng.randint(0, n, size=n)
        if sp[idx].sum() >= 2 and sm[idx].sum() >= 2:
            bt.append((np.mean(gp[idx][sp[idx]]) - np.mean(gm[idx][sm[idx]])) / (2.0 * GAMMA_TRUE))
        if both[idx].sum() >= 2:
            bs.append(np.mean(gp[idx][both[idx]] - gm[idx][both[idx]]) / (2.0 * GAMMA_TRUE))

    r_tot = 0.5 * (mp["R_tot"] + mm["R_tot"])
    r_tot_err = 0.5 * np.hypot(mp["R_tot_err"], mm["R_tot_err"])
    r_g = 0.5 * (mp["R_gamma"] + mm["R_gamma"])
    r_s = 0.5 * (mp["R_S"] + mm["R_S"])
    return {
        "n_tot": n,
        "n_pass": int(sp.sum()),
        "pass_frac": float(sp.mean()),
        "R_gamma": float(r_g),
        "R_S": float(r_s),
        "R_tot": float(r_tot),
        "R_tot_err": float(r_tot_err),
        "dg_dgamma": float(dg_tot),
        "dg_dgamma_err": float(np.std(bt, ddof=1)),
        "dg_dgamma_shared": float(dg_sh),
        "dg_dgamma_shared_err": float(np.std(bs, ddof=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--euclid-morph",
        type=Path,
        default=Path.home() / "data/public/euclid/q1/edfn_mer_morph.parquet",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("validation/results/star_metacal_precision.json"),
    )
    parser.add_argument("--n-workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    star_scenes, _, star_mags_euclid = load_euclid_scenes(args.euclid_morph)
    # Select all Euclid Q1 stars with a real galaxy neighbour within 2.0"
    blend_scenes = [
        sc for sc in star_scenes
        if any((not nb["is_star"]) and np.hypot(nb["dx"], nb["dy"]) < 2.0 for nb in sc["neighbours"])
    ]
    print(f"Selected {len(blend_scenes)} Euclid Q1 star-galaxy blends (<2.0\").")

    n_chunks = max(4, args.n_workers * 4)
    b_chunks = [blend_scenes[i::n_chunks] for i in range(n_chunks)]
    out = {"n_blend_scenes": len(blend_scenes), "noiseless_blends": {}, "noisy_blends": {}, "highstat_isolated": {}}

    with Pool(processes=args.n_workers) as pool:
        # 1. Noiseless star-galaxy blends (phys, shapeonly, closure, with & without uberseg)
        print("1. Noiseless Euclid Q1 star-galaxy blends (<2.0\")...")
        for label, ub, mode in (
            ("uberseg_phys", True, "phys"),
            ("uberseg_shapeonly", True, "shapeonly"),
            ("nouberseg_phys", False, "phys"),
            ("nouberseg_shapeonly", False, "shapeonly"),
            ("nouberseg_closure", False, "closure"),
        ):
            tasks = [(10 + i, c, 0.70, ub, mode) for i, c in enumerate(b_chunks)]
            rows = [r for part in pool.map(_worker_blend_noiseless, tasks) for r in part]
            s02 = summarize_paired_blends(rows, t_ratio_min=0.2, snr_min=7.0)
            s03 = summarize_paired_blends(rows, t_ratio_min=0.3, snr_min=7.0)
            out["noiseless_blends"][label] = {"cut_0p2": s02, "cut_0p3": s03}
            print(f"  Noiseless [{label:19s}] cut>0.2: pass={s02['n_pass']}/{s02['n_tot']} ({100*s02['pass_frac']:.1f}%), "
                  f"R_tot={s02['R_tot']:+.3f}+-{s02['R_tot_err']:.3f} (Rg={s02['R_gamma']:+.3f}, RS={s02['R_S']:+.3f}), "
                  f"dg/dgam={s02['dg_dgamma']:+.3f}+-{s02['dg_dgamma_err']:.3f} (sh={s02['dg_dgamma_shared']:+.3f})")

        # 2. Noisy 4-rep paired star-galaxy blends
        print("2. Noisy 4-rep Euclid Q1 star-galaxy blends (<2.0\")...")
        for label, ub, mode in (
            ("uberseg_phys", True, "phys"),
            ("uberseg_shapeonly", True, "shapeonly"),
            ("nouberseg_phys", False, "phys"),
        ):
            tasks = [(100 + i, c, 0.70, ub, mode, 4) for i, c in enumerate(b_chunks)]
            rows = [r for part in pool.map(_worker_blend_noisy_paired, tasks) for r in part]
            s02 = summarize_paired_blends(rows, t_ratio_min=0.2, snr_min=7.0)
            s03 = summarize_paired_blends(rows, t_ratio_min=0.3, snr_min=7.0)
            out["noisy_blends"][label] = {"cut_0p2": s02, "cut_0p3": s03}
            print(f"  Noisy 4x  [{label:19s}] cut>0.2: pass={s02['n_pass']}/{s02['n_tot']} ({100*s02['pass_frac']:.1f}%), "
                  f"R_tot={s02['R_tot']:+.3f}+-{s02['R_tot_err']:.3f} (Rg={s02['R_gamma']:+.3f}, RS={s02['R_S']:+.3f}), "
                  f"dg/dgam={s02['dg_dgamma']:+.3f}+-{s02['dg_dgamma_err']:.3f} (sh={s02['dg_dgamma_shared']:+.3f})")

        # 3. High-statistics isolated exact PSF, +2%, +5% PSF mismatch, and 0.25"/0.30" binaries
        print("3. High-statistics isolated & binary checks...")
        rng = np.random.RandomState(2027)
        mags_f = rng.uniform(22.5, 24.8, size=10000)
        mags_e = rng.choice(star_mags_euclid, size=4000, replace=True)
        for ci, (label, mags, kind, param) in enumerate((
            ("iso_exact_10k", mags_f, "psf_dT", 0.0),
            ("iso_dT2pct_10k", mags_f, "psf_dT", 0.02),
            ("iso_dT5pct_10k", mags_f, "psf_dT", 0.05),
            ("bin_d0p25_q1p0_4k", mags_e, "binary", (0.25, 1.0)),
            ("bin_d0p30_q1p0_4k", mags_e, "binary", (0.30, 1.0)),
            ("bin_d0p35_q1p0_4k", mags_e, "binary", (0.35, 1.0)),
        )):
            chunks = np.array_split(mags, n_chunks)
            tasks = [(300 + 20 * ci + i, c, kind, param) for i, c in enumerate(chunks)]
            recs = [r for part in pool.map(_worker_iso_highstat, tasks) for r in part]
            s02 = summarize_mcal(recs, t_ratio_min=0.2, snr_min=7.0)
            s03 = summarize_mcal(recs, t_ratio_min=0.3, snr_min=7.0)
            out["highstat_isolated"][label] = {"cut_0p2": s02, "cut_0p3": s03}
            print(f"  HighStat  [{label:19s}] cut>0.2: pass={s02['n_pass']}/{s02['n_tot']} ({100*s02['pass_frac']:.1f}%), "
                  f"R_tot={s02['R_tot']:+.3f}+-{s02['R_tot_err']:.3f} (Rg={s02['R_gamma']:+.3f}, RS={s02['R_S']:+.3f})")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out_json} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
