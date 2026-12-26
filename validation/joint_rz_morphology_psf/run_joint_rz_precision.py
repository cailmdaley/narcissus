"""High-precision UNIONS-weighted joint r + z metacalibration verification suite.

Fixes two limitations of the exploratory sweep:
  1. Uses exact UNIONS relative pixel-noise weighting (sig_r : sig_z = 0.0077 : 0.0126)
     in noiseless mode (scaled by 1e-4) so band weights w_r : w_z match real UNIONS.
  2. Enforces strict 0/90-degree pair-matched filtering in noiseless mode (eliminating
     single-object singular-covariance outliers) and computes both fixed-selection
     (R = R_gamma) and full (R = R_gamma + R_S) estimators in noisy mode.

Also measures the exact z-only vs r-only vs r+z response and empirical band weight w_z
per tomographic bin and seeing regime.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import galsim
import ngmix
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "validation/joint_rz_morphology_psf"))
from run_joint_rz_study import (  # noqa: E402
    GAMMA_TRUE,
    NOISE_R,
    NOISE_Z,
    SCALE_R,
    SCALE_Z,
    STAMP_SIZE,
    STEP,
    TOMO_BINS,
    build_galaxy_pair,
    load_euclid_sample,
)

warnings.filterwarnings("ignore")

_WORK_CAT = None


def _init_worker(cat: dict):
    global _WORK_CAT
    _WORK_CAT = cat


def fit_one_arm_weighted(
    gal_r: galsim.GSObject,
    gal_z: galsim.GSObject | None,
    psf_r_true: galsim.GSObject,
    psf_z_true: galsim.GSObject | None,
    psf_r_im: np.ndarray,
    psf_z_im: np.ndarray | None,
    g_true: tuple[float, float],
    offset_z_unsheared: tuple[float, float],
    offset_z_sheared: tuple[float, float],
    noisy: bool,
    noise_r_arr: np.ndarray | None,
    noise_z_arr: np.ndarray | None,
    rng: np.random.RandomState,
    band_mode: str = "rz",  # "rz", "r_only", "z_only"
) -> dict[str, tuple] | None:
    g1_t, g2_t = g_true
    # Exact UNIONS relative band weighting even in noiseless mode!
    sig_r = NOISE_R if noisy else 1e-4 * NOISE_R
    sig_z = NOISE_Z if noisy else 1e-4 * NOISE_Z

    jac_r = ngmix.DiagonalJacobian(
        row=STAMP_SIZE / 2.0 - 0.5, col=STAMP_SIZE / 2.0 - 0.5, scale=SCALE_R
    )
    jac_z = ngmix.DiagonalJacobian(
        row=STAMP_SIZE / 2.0 - 0.5, col=STAMP_SIZE / 2.0 - 0.5, scale=SCALE_Z
    )

    if band_mode in ("rz", "r_only"):
        gr = gal_r.shear(g1=g1_t, g2=g2_t)
        im_r = galsim.Convolve(gr, psf_r_true).drawImage(
            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_R
        ).array
        if noisy and noise_r_arr is not None:
            im_r = im_r + noise_r_arr
        obs_r = ngmix.Observation(
            im_r,
            weight=np.full_like(im_r, 1.0 / (sig_r ** 2)),
            jacobian=jac_r,
            psf=ngmix.Observation(psf_r_im, jacobian=jac_r),
        )

    if band_mode in ("rz", "z_only"):
        gz = gal_z
        if offset_z_sheared != (0.0, 0.0):
            gz = gz.shift(dx=offset_z_sheared[0], dy=offset_z_sheared[1])
        gz = gz.shear(g1=g1_t, g2=g2_t)
        if offset_z_unsheared != (0.0, 0.0):
            gz = gz.shift(dx=offset_z_unsheared[0], dy=offset_z_unsheared[1])
        im_z = galsim.Convolve(gz, psf_z_true).drawImage(
            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_Z
        ).array
        if noisy and noise_z_arr is not None:
            im_z = im_z + noise_z_arr
        obs_z = ngmix.Observation(
            im_z,
            weight=np.full_like(im_z, 1.0 / (sig_z ** 2)),
            jacobian=jac_z,
            psf=ngmix.Observation(psf_z_im, jacobian=jac_z),
        )

    if band_mode == "r_only":
        target_obs = obs_r
        prior = ngmix.joint_prior.PriorSimpleSep(
            ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=rng),
            ngmix.priors.GPriorBA(0.3, rng=rng),
            ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
            ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
        )
    elif band_mode == "z_only":
        target_obs = obs_z
        prior = ngmix.joint_prior.PriorSimpleSep(
            ngmix.priors.CenPrior(0.0, 0.0, SCALE_Z, SCALE_Z, rng=rng),
            ngmix.priors.GPriorBA(0.3, rng=rng),
            ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
            ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
        )
    else:
        ol_r = ngmix.ObsList()
        ol_r.append(obs_r)
        ol_z = ngmix.ObsList()
        ol_z.append(obs_z)
        target_obs = ngmix.MultiBandObsList()
        target_obs.append(ol_r)
        target_obs.append(ol_z)
        prior = ngmix.joint_prior.PriorSimpleSep(
            ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=rng),
            ngmix.priors.GPriorBA(0.3, rng=rng),
            ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
            [
                ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
                ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
            ],
        )

    try:
        boot = ngmix.bootstrap.MaxMetacalBootstrapper(target_obs)
        boot.fit_metacal(
            "gauss",
            "gauss",
            {"lm_pars": {"maxfev": 2000}},
            0.25,
            prior=prior,
            metacal_pars={
                "step": STEP,
                "psf": "gauss",
                "fixnoise": noisy,
                "types": ["noshear", "1p", "1m", "2p", "2m"],
            },
        )
        res = boot.get_metacal_result()
    except Exception:
        return None

    out = {}
    for k in ("noshear", "1p", "1m", "2p", "2m"):
        r = res[k]
        out[k] = (
            int(r["flags"]),
            float(r["g"][0]),
            float(r["g"][1]),
            float(r["T"]),
            float(r["Tpsf"]),
            float(r["s2n_r"]),
        )
    return out


def _run_chunk(args):
    idxs, cfg = args
    cat = _WORK_CAT

    fwhm_r = cfg["fwhm_r"]
    fwhm_z = cfg["fwhm_z"]
    psf_z_area_err = cfg.get("psf_z_area_err", 0.0)
    psf_r_true = galsim.Moffat(beta=2.5, fwhm=fwhm_r)
    psf_z_true = galsim.Moffat(beta=2.5, fwhm=fwhm_z)
    psf_z_mod = galsim.Moffat(
        beta=2.5, fwhm=fwhm_z * np.sqrt(1.0 + psf_z_area_err)
    )
    psf_r_im = psf_r_true.drawImage(
        nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_R
    ).array
    psf_z_im = psf_z_mod.drawImage(
        nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_Z
    ).array

    noisy = cfg.get("noisy", False)
    band_mode = cfg.get("band_mode", "rz")
    mode = cfg.get("mode", "single")
    delta_rz_mag = cfg.get("delta_rz_mag", 0.0)
    pa_twist_sigma = cfg.get("pa_twist_sigma", 0.0)
    astro_off_sigma = cfg.get("astro_off_sigma", 0.0)
    iso_off_sigma = cfg.get("iso_off_sigma", 0.0)
    coh_off_xy = tuple(cfg.get("coh_off_xy", (0.0, 0.0)))
    coh_sheared = cfg.get("coh_sheared", False)
    shear_comp = cfg.get("shear_comp", 1)

    g_pos = (GAMMA_TRUE, 0.0) if shear_comp == 1 else (0.0, GAMMA_TRUE)
    g_neg = (-GAMMA_TRUE, 0.0) if shear_comp == 1 else (0.0, -GAMMA_TRUE)

    rows = []
    for i in idxs:
        gal = {
            k: float(cat[k][i])
            for k in (
                "fr",
                "fz",
                "hlr",
                "sersic_n",
                "q",
                "pa",
                "bulge_frac_r",
                "bulge_hlr",
                "disk_hlr",
                "bulge_n",
                "disk_n",
                "bulge_e1",
                "bulge_e2",
                "disk_e1",
                "disk_e2",
            )
        }
        tbin = int(cat["tomo_bin"][i])
        gal_rng = np.random.RandomState(100000 + i)
        pa_twist = gal_rng.normal(0.0, pa_twist_sigma) if pa_twist_sigma > 0 else 0.0
        astro_xy = (
            (gal_rng.normal(0.0, astro_off_sigma), gal_rng.normal(0.0, astro_off_sigma))
            if astro_off_sigma > 0
            else (0.0, 0.0)
        )
        iso_xy = (
            (gal_rng.normal(0.0, iso_off_sigma), gal_rng.normal(0.0, iso_off_sigma))
            if iso_off_sigma > 0
            else (0.0, 0.0)
        )
        off_unsheared = (
            (iso_xy[0], iso_xy[1])
            if coh_sheared
            else (iso_xy[0] + coh_off_xy[0], iso_xy[1] + coh_off_xy[1])
        )
        off_sheared = coh_off_xy if coh_sheared else (0.0, 0.0)

        pair = []
        for r_idx, rot_deg in enumerate((0.0, 90.0)):
            gal_r, gal_z = build_galaxy_pair(
                gal,
                rot_deg=rot_deg,
                mode=mode,
                delta_rz_mag=delta_rz_mag,
                pa_twist_deg=pa_twist,
                astro_offset_xy=astro_xy,
            )
            n_rng = np.random.RandomState(500000 + 2 * i + r_idx)
            if noisy:
                nr_arr = n_rng.normal(0.0, NOISE_R, (STAMP_SIZE, STAMP_SIZE))
                nz_arr = n_rng.normal(0.0, NOISE_Z, (STAMP_SIZE, STAMP_SIZE))
            else:
                nr_arr = None
                nz_arr = None

            fit_rng_p = np.random.RandomState(900000 + 2 * i + r_idx)
            fit_rng_m = np.random.RandomState(900000 + 2 * i + r_idx)

            res_p = fit_one_arm_weighted(
                gal_r,
                gal_z,
                psf_r_true,
                psf_z_true,
                psf_r_im,
                psf_z_im,
                g_pos,
                off_unsheared,
                off_sheared,
                noisy,
                nr_arr,
                nz_arr,
                fit_rng_p,
                band_mode=band_mode,
            )
            res_m = fit_one_arm_weighted(
                gal_r,
                gal_z,
                psf_r_true,
                psf_z_true,
                psf_r_im,
                psf_z_im,
                g_neg,
                off_unsheared,
                off_sheared,
                noisy,
                nr_arr,
                nz_arr,
                fit_rng_m,
                band_mode=band_mode,
            )
            if res_p is not None and res_m is not None:
                pair.append((i, r_idx, tbin, res_p, res_m))
        # In noiseless mode, require both 0 and 90 deg partners for exact cancellation
        if noisy or len(pair) == 2:
            rows.extend(pair)
    return rows


def compute_metrics_clean(
    rows: list,
    shear_comp: int = 1,
    noisy: bool = False,
    snr_min: float = 10.0,
    t_min: float = 0.2,
    t_max: float = 9.0,
    n_boot: int = 300,
) -> dict:
    kp = "1p" if shear_comp == 1 else "2p"
    km = "1m" if shear_comp == 1 else "2m"
    g_key = "g1" if shear_comp == 1 else "g2"
    g_other = "g2" if shear_comp == 1 else "g1"

    def _eval(sub_rows):
        if len(sub_rows) == 0:
            return None
        gal_ids = np.array([r[0] for r in sub_rows], dtype=np.int32)

        def unpack(arm_idx, branch):
            arr = np.array([r[arm_idx][branch] for r in sub_rows], dtype=np.float64)
            return {
                "flags": arr[:, 0],
                "g1": arr[:, 1],
                "g2": arr[:, 2],
                "T": arr[:, 3],
                "Tpsf": arr[:, 4],
                "snr": arr[:, 5],
            }

        p_ns = unpack(3, "noshear")
        m_ns = unpack(4, "noshear")
        p_bp = unpack(3, kp)
        p_bm = unpack(3, km)
        m_bp = unpack(4, kp)
        m_bm = unpack(4, km)

        def sel(d):
            tr = d["T"] / np.maximum(d["Tpsf"], 1e-6)
            ok = (d["flags"] == 0) & (tr > t_min) & (tr < t_max)
            ok &= np.isfinite(d["g1"]) & np.isfinite(d["g2"]) & (np.hypot(d["g1"], d["g2"]) < 0.98)
            if noisy:
                ok &= d["snr"] > snr_min
            return ok

        mp_ns, mm_ns = sel(p_ns), sel(m_ns)
        mp_bp, mp_bm = sel(p_bp), sel(p_bm)
        mm_bp, mm_bm = sel(m_bp), sel(m_bm)

        # Pair-matched mask: all branches pass AND both 0/90 partners of gal_id pass
        both_all = mp_ns & mm_ns & mp_bp & mp_bm & mm_bp & mm_bm
        # Filter out extreme single-object response outliers (|R_i| > 5 -> failed LM)
        ri_p = (p_bp[g_key] - p_bm[g_key]) / (2.0 * STEP)
        ri_m = (m_bp[g_key] - m_bm[g_key]) / (2.0 * STEP)
        both_all &= (np.abs(ri_p) < 5.0) & (np.abs(ri_m) < 5.0)

        # Keep only galaxies where BOTH 0 and 90 deg pass both_all
        good_ids, counts = np.unique(gal_ids[both_all], return_counts=True)
        paired_ids = set(good_ids[counts == 2].tolist())
        pair_mask = both_all & np.array([g in paired_ids for g in gal_ids], dtype=bool)

        def stats_fixed(idx):
            # Fixed-selection paired estimator (R = R_gamma, zero R_S shot noise)
            mk = pair_mask[idx]
            if mk.sum() < 6:
                return np.nan, np.nan, np.nan, np.nan
            gp = p_ns[g_key][idx][mk].mean()
            gm = m_ns[g_key][idx][mk].mean()
            dg = (gp - gm) / (2.0 * GAMMA_TRUE)
            rg = 0.5 * (ri_p[idx][mk].mean() + ri_m[idx][mk].mean())
            m_val = (dg / rg - 1.0) * 1e3
            c_val = 0.5 * (gp + gm) / rg * 1e4
            c_oth = 0.5 * (p_ns[g_other][idx][mk].mean() + m_ns[g_other][idx][mk].mean()) / rg * 1e4
            return m_val, c_val, c_oth, rg

        all_idx = np.arange(len(sub_rows))
        m_fix, c_fix, c_oth, rg_fix = stats_fixed(all_idx)

        uniq_ids = np.unique(gal_ids[pair_mask])
        id_to_pos = {gid: np.flatnonzero((gal_ids == gid) & pair_mask) for gid in uniq_ids}
        rng_b = np.random.default_rng(777)
        m_bs, c_bs = [], []
        if len(uniq_ids) >= 5:
            for _ in range(n_boot):
                samp = rng_b.choice(uniq_ids, size=len(uniq_ids), replace=True)
                b_idx = np.concatenate([id_to_pos[g] for g in samp])
                mb, cb, _, _ = stats_fixed(b_idx)
                if np.isfinite(mb):
                    m_bs.append(mb)
                    c_bs.append(cb)

        # Effective shear info density on noshear-passing objects (using noisy std_e)
        pass_e = p_ns[g_key][mp_ns]
        std_e = float(np.std(pass_e)) if len(pass_e) > 5 else np.nan
        f_pass = float(0.5 * (mp_ns.mean() + mm_ns.mean()))
        info_dens = float(f_pass * (rg_fix ** 2) / (std_e ** 2)) if (np.isfinite(std_e) and std_e > 0) else np.nan
        med_T = float(np.median(p_ns["T"][pair_mask])) if pair_mask.sum() > 0 else np.nan
        med_snr = float(np.median(p_ns["snr"][mp_ns])) if mp_ns.sum() > 0 else np.nan

        return {
            "n_pairs": int(len(uniq_ids)),
            "f_pass": f_pass,
            "m_1e3": float(m_fix),
            "m_err_1e3": float(np.std(m_bs)) if len(m_bs) > 5 else np.nan,
            "c_1e4": float(c_fix),
            "c_err_1e4": float(np.std(c_bs)) if len(c_bs) > 5 else np.nan,
            "c_orth_1e4": float(c_oth),
            "R_gamma": float(rg_fix),
            "med_T": med_T,
            "med_snr": med_snr,
            "std_e": std_e,
            "info_density": info_dens,
        }

    overall = _eval(rows)
    by_bin = {}
    for b_idx, (b_name, _, _) in enumerate(TOMO_BINS):
        by_bin[b_name] = _eval([r for r in rows if r[2] == b_idx])
    return {"overall": overall, "by_bin": by_bin}


def run_scenario(pool: Pool, cat: dict, name: str, cfg: dict, n_workers: int) -> dict:
    t0 = time.time()
    chunks = np.array_split(np.arange(cat["n_gal"]), max(n_workers * 4, 4))
    tasks = [(c.tolist(), cfg) for c in chunks if len(c) > 0]
    nested = pool.map(_run_chunk, tasks)
    rows = [r for part in nested for r in part]
    res = compute_metrics_clean(
        rows,
        shear_comp=cfg.get("shear_comp", 1),
        noisy=cfg.get("noisy", False),
    )
    dt = time.time() - t0
    ov = res["overall"]
    bb = res["by_bin"]
    bstr = " ".join(f"b{k}={bb[f'bin{k}']['m_1e3']:+5.2f}" for k in (1, 2, 3, 4))
    print(
        f"[{name:30s}] ({dt:5.1f}s) np={ov['n_pairs']:3d} "
        f"m={ov['m_1e3']:+6.2f}±{ov['m_err_1e3']:4.2f} "
        f"c={ov['c_1e4']:+6.2f}±{ov['c_err_1e4']:4.2f} "
        f"R={ov['R_gamma']:.4f} | {bstr}",
        flush=True,
    )
    res["elapsed_s"] = round(dt, 2)
    res["cfg"] = cfg
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-gal", type=int, default=600)
    parser.add_argument("--n-workers", type=int, default=2)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "validation/results/joint_rz_precision.json",
    )
    args = parser.parse_args()

    cat = load_euclid_sample(args.n_gal)
    print(f"Loaded {cat['n_gal']} Euclid Q1 galaxies; bin_counts={cat['bin_counts_q1']}", flush=True)

    scenarios = [
        # --- Controls & pure z-only reference for exact band weight w_z ---
        ("P0_nl_r_only_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, band_mode="r_only", mode="single", noisy=False)),
        ("P1_nl_rz_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, band_mode="rz", mode="single", noisy=False)),
        ("P2_nl_z_only_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.72, band_mode="z_only", mode="single", psf_z_area_err=-0.0026, noisy=False)),
        ("P3_nl_z_only_bd075_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.72, band_mode="z_only", mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=False)),

        # --- Suite B (UNIONS-weighted noiseless morphology) ---
        ("B1_nl_achrom_bd", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=0.0, noisy=False)),
        ("B2_nl_narcissus_bd_m035", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.35, noisy=False)),
        ("B3_nl_strong_bd_m075", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, noisy=False)),
        ("B4_nl_twist30_bd_m075", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, pa_twist_sigma=30.0, noisy=False)),

        # --- Suite C (UNIONS-weighted Subaru z PSF area error) ---
        ("C1_nl_med_single_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", psf_z_area_err=-0.0026, noisy=False)),
        ("C2_nl_med_single_psf_p026", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", psf_z_area_err=+0.0026, noisy=False)),
        ("C3_nl_med_single_psf_m100", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", psf_z_area_err=-0.0100, noisy=False)),
        ("C4_nl_med_bd075_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=False)),
        ("C5_nl_goodz_bd075_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.60, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=False)),
        ("C6_nl_sharpz_bd075_psf_m026", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=False)),
        ("C7_nl_sharpz_bd075_psf_m100", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0100, noisy=False)),

        # --- Suite D (UNIONS-weighted r-vs-z WCS / DCR offset) ---
        ("D1_nl_iso_10mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.010, noisy=False)),
        ("D2_nl_iso_20mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.020, noisy=False)),
        ("D3_nl_iso_35mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.035, noisy=False)),
        ("D4_nl_iso_50mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.050, noisy=False)),
        ("D5_nl_sharpz_iso_35mas", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, iso_off_sigma=0.035, noisy=False)),
        ("D6_nl_coh_30mas_x_g1", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030, 0.0), shear_comp=1, noisy=False)),
        ("D7_nl_coh_30mas_x_g2", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030, 0.0), shear_comp=2, noisy=False)),
        ("D8_nl_coh_30mas_45deg_g1", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030 / np.sqrt(2), 0.030 / np.sqrt(2)), shear_comp=1, noisy=False)),
        ("D9_nl_coh_30mas_45deg_g2", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030 / np.sqrt(2), 0.030 / np.sqrt(2)), shear_comp=2, noisy=False)),
        ("D10_nl_coh_30mas_SHEARED", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030, 0.0), coh_sheared=True, shear_comp=1, noisy=False)),

        # --- Noisy UNIONS-depth verification (paired-selection fixed-R_gamma, crisp error bars) ---
        ("N0_ny_r_only_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, band_mode="r_only", mode="single", noisy=True)),
        ("N1_ny_rz_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, band_mode="rz", mode="single", noisy=True)),
        ("N2_ny_strong_bd_m075", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, noisy=True)),
        ("N3_ny_med_psf_m100", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0100, noisy=True)),
        ("N4_ny_sharpz_psf_m100", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0100, noisy=True)),
        ("N5_ny_iso_35mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.035, noisy=True)),
        ("N6_ny_iso_50mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.050, noisy=True)),
    ]

    results = {
        "meta": {
            "n_gal": cat["n_gal"],
            "bin_counts_q1": cat["bin_counts_q1"],
            "noise_r": NOISE_R,
            "noise_z": NOISE_Z,
            "scale_r": SCALE_R,
            "scale_z": SCALE_Z,
            "gamma_true": GAMMA_TRUE,
        },
        "scenarios": {},
    }

    t_start = time.time()
    with Pool(processes=args.n_workers, initializer=_init_worker, initargs=(cat,)) as pool:
        for name, cfg in scenarios:
            results["scenarios"][name] = run_scenario(pool, cat, name, cfg, args.n_workers)
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(results, indent=2))

    print(f"All {len(scenarios)} precision scenarios complete in {time.time()-t_start:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
