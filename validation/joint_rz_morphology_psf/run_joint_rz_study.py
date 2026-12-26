"""Joint r + z ngmix metacalibration shear-bias audit on real Euclid Q1 galaxies.

Quantifies three physical mechanisms in UNIONS joint CFIS r + Subaru HSC z
metacalibration using real Euclid Q1 EDF-N galaxies (morphology, r & z fluxes,
and photo-z across the 4 UNIONS tomographic bins):

  Suite A: Exact-PSF baseline and r+z vs r-only shear-information gain check.
  Suite B: Astrophysical r-vs-z morphology mismatch (red bulge + blue disk
           size shrinkage, ellipticity difference, PA twist, astrophysical
           centroid offset) using Narcissus's bulge_disk_parameters.
  Suite C: Subaru HSC z PSF area error (-0.26% north mean, -1.0% outlier
           patches, +0.26% sign-flip null) across seeing ratios (0.72/0.72,
           0.72/0.60, 0.80/0.55"), tomographic bins, and r-to-z size shrinkage.
  Suite D: Relative r-vs-z astrometric/WCS/DCR centroid offsets (unsheared
           isotropic 10-50 mas, coherent directional 15-50 mas with m1/m2 and
           c1/c2 + rot45 null, and sheared-offset astrophysical control).

Usage:
    python validation/joint_rz_morphology_psf/run_joint_rz_study.py \
        --n-gal 800 --n-workers 2 \
        --out-json validation/results/joint_rz_morphology_psf.json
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

# Import Narcissus's exact bulge+disk decomposition from the worktree
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from narcissus.images.morphology import bulge_disk_parameters  # noqa: E402

warnings.filterwarnings("ignore")

SCALE_R = 0.187  # CFHT MegaCam r [arcsec/pix]
SCALE_Z = 0.168  # Subaru HSC z [arcsec/pix]
STAMP_SIZE = 51
STEP = 0.01
GAMMA_TRUE = 0.02
ZP_UJY = 23.9

# UNIONS depths: MegaCam r 5-sigma ~ 24.8, Subaru WISHES z 5-sigma ~ 24.15
NOISE_R = 0.0077  # uJy/pix -> S/N ~ 10 for r=24.5 galaxies
NOISE_Z = 0.0126  # uJy/pix -> ~0.65 mag shallower than r at equal seeing

TOMO_BINS = [
    ("bin1", 0.10, 0.38),
    ("bin2", 0.38, 0.55),
    ("bin3", 0.55, 0.75),
    ("bin4", 0.75, 1.20),
]


def load_euclid_sample(n_gal: int, seed: int = 20261226) -> dict[str, np.ndarray]:
    """Load stratified real Euclid Q1 EDF-N galaxies across the 4 UNIONS z-bins."""
    base = Path.home() / "data/public/euclid/q1"
    m = pq.read_table(base / "edfn_mer_morph.parquet").to_pandas()
    p = pq.read_table(
        base / "edfn_mer_ugrizYJH.parquet",
        columns=["object_id", "fr", "er", "fz", "ez"],
    ).to_pandas()
    z = pq.read_table(base / "edfn_phz.parquet").to_pandas()
    df = m.merge(p, on="object_id").merge(z, on="object_id")

    mask = (
        (df["point_like_prob"] < 0.1)
        & (df["fr"] > 0)
        & (df["fz"] > 0)
        & np.isfinite(df["sersic_re"])
        & (df["sersic_re"] >= 0.08)
        & (df["sersic_re"] <= 1.8)
        & np.isfinite(df["sersic_n"])
        & (df["sersic_n"] >= 0.3)
        & (df["sersic_n"] <= 6.0)
        & np.isfinite(df["sersic_q"])
        & (df["sersic_q"] >= 0.12)
        & (df["sersic_q"] <= 1.0)
        & np.isfinite(df["phz_median"])
    )
    df = df[mask].copy()
    df["mag_r"] = ZP_UJY - 2.5 * np.log10(df["fr"])
    df["mag_z"] = ZP_UJY - 2.5 * np.log10(df["fz"])
    df = df[(df["mag_r"] >= 19.0) & (df["mag_r"] <= 24.5)].copy()

    rng = np.random.default_rng(seed)
    n_per_bin = n_gal // len(TOMO_BINS)
    chunks = []
    bin_counts = {}
    for b_idx, (b_name, zlo, zhi) in enumerate(TOMO_BINS):
        sub = df[(df["phz_median"] >= zlo) & (df["phz_median"] < zhi)].copy()
        bin_counts[b_name] = int(len(sub))
        take = min(n_per_bin, len(sub))
        chosen = sub.iloc[rng.choice(len(sub), size=take, replace=False)].copy()
        chosen["tomo_bin"] = b_idx
        chunks.append(chosen)

    cat = chunks[0].__class__.concat if hasattr(chunks[0].__class__, "concat") else None
    import pandas as pd

    out_df = pd.concat(chunks, ignore_index=True)

    # Compute Narcissus bulge+disk parameters
    hlr = out_df["sersic_re"].to_numpy(dtype=np.float64)
    n_ser = out_df["sersic_n"].to_numpy(dtype=np.float64)
    q = out_df["sersic_q"].to_numpy(dtype=np.float64)
    pa = np.nan_to_num(out_df["sersic_angle"].to_numpy(dtype=np.float64), nan=0.0)
    bd = bulge_disk_parameters(hlr, n_ser, q, pa)

    # Bin weights proportional to true Euclid Q1 counts in each bin
    total_q1 = sum(bin_counts.values())
    bin_weights = np.array([bin_counts[b[0]] / total_q1 for b in TOMO_BINS])

    return {
        "n_gal": len(out_df),
        "bin_counts_q1": bin_counts,
        "bin_weights": bin_weights,
        "tomo_bin": out_df["tomo_bin"].to_numpy(dtype=np.int32),
        "fr": out_df["fr"].to_numpy(dtype=np.float64),
        "fz": out_df["fz"].to_numpy(dtype=np.float64),
        "mag_r": out_df["mag_r"].to_numpy(dtype=np.float64),
        "mag_z": out_df["mag_z"].to_numpy(dtype=np.float64),
        "phz": out_df["phz_median"].to_numpy(dtype=np.float64),
        "hlr": hlr,
        "sersic_n": n_ser,
        "q": q,
        "pa": pa,
        **bd,
    }


def band_bulge_frac(f_r: float, delta_rz_mag: float) -> float:
    """Bulge flux fraction in z given r-band fraction f_r and bulge-minus-disk Delta(z-r)."""
    # delta_rz_mag < 0 means bulge is brighter in z relative to disk (redder bulge)
    ratio = 10.0 ** (-0.4 * delta_rz_mag)
    return float((f_r * ratio) / (f_r * ratio + (1.0 - f_r)))


def build_galaxy_pair(
    gal: dict[str, float],
    rot_deg: float,
    mode: str,
    delta_rz_mag: float = 0.0,
    pa_twist_deg: float = 0.0,
    astro_offset_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[galsim.GSObject, galsim.GSObject]:
    """Build pre-shear (gal_r, gal_z) GalSim profiles for one galaxy at orientation rot_deg."""
    fr = gal["fr"]
    fz = gal["fz"]

    if mode == "single":
        n_c = float(np.clip(gal["sersic_n"], 0.5, 4.5))
        q = float(gal["q"])
        e = (1.0 - q) / (1.0 + q)
        ang = np.radians(2.0 * (gal["pa"] + rot_deg))
        base = galsim.Sersic(n=n_c, half_light_radius=float(gal["hlr"]), flux=1.0).shear(
            g1=e * np.cos(ang), g2=e * np.sin(ang)
        )
        return base.withFlux(fr), base.withFlux(fz)

    # Two-component bulge + disk (Narcissus morphology)
    f_r = float(gal["bulge_frac_r"])
    f_z = band_bulge_frac(f_r, delta_rz_mag) if delta_rz_mag != 0.0 else f_r

    b_n = float(np.clip(gal["bulge_n"], 0.5, 4.5))
    d_n = float(np.clip(gal["disk_n"], 0.5, 4.5))

    # Rotate bulge and disk ellipticities by rot_deg (and bulge by extra pa_twist_deg)
    def rot_e(e1: float, e2: float, deg: float) -> tuple[float, float]:
        rad = np.radians(2.0 * deg)
        c, s = np.cos(rad), np.sin(rad)
        return e1 * c - e2 * s, e1 * s + e2 * c

    be1, be2 = rot_e(gal["bulge_e1"], gal["bulge_e2"], rot_deg + pa_twist_deg)
    de1, de2 = rot_e(gal["disk_e1"], gal["disk_e2"], rot_deg)

    bulge = galsim.Sersic(n=b_n, half_light_radius=float(gal["bulge_hlr"]), flux=1.0).shear(
        g1=be1, g2=be2
    )
    disk = galsim.Sersic(n=d_n, half_light_radius=float(gal["disk_hlr"]), flux=1.0).shear(
        g1=de1, g2=de2
    )
    if astro_offset_xy != (0.0, 0.0):
        # Rotate astrophysical offset with galaxy orientation so it cancels in 0/90 pair
        rad = np.radians(rot_deg)
        ox, oy = astro_offset_xy
        rx = ox * np.cos(rad) - oy * np.sin(rad)
        ry = ox * np.sin(rad) + oy * np.cos(rad)
        disk = disk.shift(dx=rx, dy=ry)

    gal_r = bulge.withFlux(fr * f_r) + disk.withFlux(fr * (1.0 - f_r))
    gal_z = bulge.withFlux(fz * f_z) + disk.withFlux(fz * (1.0 - f_z))
    return gal_r, gal_z


def fit_one_arm(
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
    r_only: bool = False,
) -> dict[str, tuple] | None:
    """Draw stamp(s), run ngmix metacalibration, and return per-branch fit summary."""
    g1_t, g2_t = g_true
    gr = gal_r.shear(g1=g1_t, g2=g2_t)
    im_r = galsim.Convolve(gr, psf_r_true).drawImage(
        nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_R
    ).array
    sig_r = NOISE_R if noisy else 1e-4
    if noisy and noise_r_arr is not None:
        im_r = im_r + noise_r_arr

    jac_r = ngmix.DiagonalJacobian(
        row=STAMP_SIZE / 2.0 - 0.5, col=STAMP_SIZE / 2.0 - 0.5, scale=SCALE_R
    )
    obs_r = ngmix.Observation(
        im_r,
        weight=np.full_like(im_r, 1.0 / (sig_r ** 2)),
        jacobian=jac_r,
        psf=ngmix.Observation(psf_r_im, jacobian=jac_r),
    )

    if r_only:
        prior = ngmix.joint_prior.PriorSimpleSep(
            ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=rng),
            ngmix.priors.GPriorBA(0.3, rng=rng),
            ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
            ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
        )
        target_obs = obs_r
    else:
        gz = gal_z
        if offset_z_sheared != (0.0, 0.0):
            gz = gz.shift(dx=offset_z_sheared[0], dy=offset_z_sheared[1])
        gz = gz.shear(g1=g1_t, g2=g2_t)
        if offset_z_unsheared != (0.0, 0.0):
            gz = gz.shift(dx=offset_z_unsheared[0], dy=offset_z_unsheared[1])
        im_z = galsim.Convolve(gz, psf_z_true).drawImage(
            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_Z
        ).array
        sig_z = NOISE_Z if noisy else 1e-4
        if noisy and noise_z_arr is not None:
            im_z = im_z + noise_z_arr

        jac_z = ngmix.DiagonalJacobian(
            row=STAMP_SIZE / 2.0 - 0.5, col=STAMP_SIZE / 2.0 - 0.5, scale=SCALE_Z
        )
        obs_z = ngmix.Observation(
            im_z,
            weight=np.full_like(im_z, 1.0 / (sig_z ** 2)),
            jacobian=jac_z,
            psf=ngmix.Observation(psf_z_im, jacobian=jac_z),
        )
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


# Global worker state for multiprocessing
_WORK_CAT = None


def _init_worker(cat: dict):
    global _WORK_CAT
    _WORK_CAT = cat


def _run_galaxy_chunk(args):
    """Run one scenario on a chunk of galaxies (0 and 90 deg, +gamma and -gamma)."""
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
    r_only = cfg.get("r_only", False)
    mode = cfg.get("mode", "single")
    delta_rz_mag = cfg.get("delta_rz_mag", 0.0)
    pa_twist_sigma = cfg.get("pa_twist_sigma", 0.0)
    astro_off_sigma = cfg.get("astro_off_sigma", 0.0)
    iso_off_sigma = cfg.get("iso_off_sigma", 0.0)
    coh_off_xy = tuple(cfg.get("coh_off_xy", (0.0, 0.0)))
    coh_sheared = cfg.get("coh_sheared", False)
    shear_comp = cfg.get("shear_comp", 1)  # 1 -> g1, 2 -> g2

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
        if iso_off_sigma > 0:
            iso_xy = (
                gal_rng.normal(0.0, iso_off_sigma),
                gal_rng.normal(0.0, iso_off_sigma),
            )
        else:
            iso_xy = (0.0, 0.0)

        off_unsheared = (
            (iso_xy[0], iso_xy[1])
            if coh_sheared
            else (iso_xy[0] + coh_off_xy[0], iso_xy[1] + coh_off_xy[1])
        )
        off_sheared = coh_off_xy if coh_sheared else (0.0, 0.0)

        for r_idx, rot_deg in enumerate((0.0, 90.0)):
            gal_r, gal_z = build_galaxy_pair(
                gal,
                rot_deg=rot_deg,
                mode=mode,
                delta_rz_mag=delta_rz_mag,
                pa_twist_deg=pa_twist,
                astro_offset_xy=astro_xy,
            )
            # Paired noise between +gamma and -gamma for variance cancellation
            n_rng = np.random.RandomState(500000 + 2 * i + r_idx)
            if noisy:
                nr_arr = n_rng.normal(0.0, NOISE_R, (STAMP_SIZE, STAMP_SIZE))
                nz_arr = n_rng.normal(0.0, NOISE_Z, (STAMP_SIZE, STAMP_SIZE))
            else:
                nr_arr = None
                nz_arr = None

            fit_rng_p = np.random.RandomState(900000 + 2 * i + r_idx)
            fit_rng_m = np.random.RandomState(900000 + 2 * i + r_idx)

            res_p = fit_one_arm(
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
                r_only=r_only,
            )
            res_m = fit_one_arm(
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
                r_only=r_only,
            )
            if res_p is not None and res_m is not None:
                rows.append((i, r_idx, tbin, res_p, res_m))
    return rows


def compute_shear_metrics(
    rows: list,
    shear_comp: int = 1,
    noisy: bool = False,
    snr_min: float = 10.0,
    t_min: float = 0.2,
    t_max: float = 9.0,
    bin_weights: np.ndarray | None = None,
    n_boot: int = 300,
) -> dict:
    """Compute m, c, R_gamma, R_S, R_tot, and bootstrap errors (paired by galaxy ID)."""
    c_idx = 0 if shear_comp == 1 else 1  # g1 or g2
    kp = "1p" if shear_comp == 1 else "2p"
    km = "1m" if shear_comp == 1 else "2m"

    def _eval_subset(sub_rows):
        if len(sub_rows) == 0:
            return None
        # Unpack per-object (galaxy i, rot r_idx)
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

        def sel_mask(d):
            tr = d["T"] / np.maximum(d["Tpsf"], 1e-6)
            ok = (d["flags"] == 0) & (tr > t_min) & (tr < t_max)
            if noisy:
                ok &= d["snr"] > snr_min
            return ok

        mp_ns = sel_mask(p_ns)
        mm_ns = sel_mask(m_ns)
        mp_bp = sel_mask(p_bp)
        mp_bm = sel_mask(p_bm)
        mm_bp = sel_mask(m_bp)
        mm_bm = sel_mask(m_bm)

        # For noiseless, require all branches pass to keep exact pair cancellation
        if not noisy:
            both_ok = mp_ns & mm_ns & mp_bp & mp_bm & mm_bp & mm_bm
            mp_ns = mm_ns = mp_bp = mp_bm = mm_bp = mm_bm = both_ok

        g_key = "g1" if shear_comp == 1 else "g2"
        g_other = "g2" if shear_comp == 1 else "g1"

        def stats_from_indices(idx):
            s_p_ns = mp_ns[idx]
            s_m_ns = mm_ns[idx]
            if s_p_ns.sum() < 5 or s_m_ns.sum() < 5:
                return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

            gp_mean = p_ns[g_key][idx][s_p_ns].mean()
            gm_mean = m_ns[g_key][idx][s_m_ns].mean()
            dg = (gp_mean - gm_mean) / (2.0 * GAMMA_TRUE)

            # R_gamma on noshear-selected sample
            rg_p = (
                (p_bp[g_key][idx][s_p_ns] - p_bm[g_key][idx][s_p_ns]).mean()
                / (2.0 * STEP)
            )
            rg_m = (
                (m_bp[g_key][idx][s_m_ns] - m_bm[g_key][idx][s_m_ns]).mean()
                / (2.0 * STEP)
            )
            R_g = 0.5 * (rg_p + rg_m)

            # R_S from selection on sheared branches
            s_p_bp = mp_bp[idx]
            s_p_bm = mp_bm[idx]
            s_m_bp = mm_bp[idx]
            s_m_bm = mm_bm[idx]
            rs_p = (
                (p_ns[g_key][idx][s_p_bp].mean() - p_ns[g_key][idx][s_p_bm].mean())
                / (2.0 * STEP)
            )
            rs_m = (
                (m_ns[g_key][idx][s_m_bp].mean() - m_ns[g_key][idx][s_m_bm].mean())
                / (2.0 * STEP)
            )
            R_s = 0.5 * (rs_p + rs_m)
            R_tot = R_g + R_s

            m_val = (dg / R_tot - 1.0) * 1e3
            c_val = 0.5 * (gp_mean + gm_mean) / R_tot * 1e4  # in 10^-4
            c_oth = (
                0.5
                * (
                    p_ns[g_other][idx][s_p_ns].mean()
                    + m_ns[g_other][idx][s_m_ns].mean()
                )
                / R_tot
                * 1e4
            )
            return m_val, c_val, c_oth, R_g, R_s, R_tot, float(0.5 * (s_p_ns.mean() + s_m_ns.mean()))

        all_idx = np.arange(len(sub_rows))
        m_val, c_val, c_oth, R_g, R_s, R_tot, f_pass = stats_from_indices(all_idx)

        # Pair-clustered bootstrap over unique galaxy IDs
        uniq_ids = np.unique(gal_ids)
        id_to_pos = {gid: np.flatnonzero(gal_ids == gid) for gid in uniq_ids}
        rng_b = np.random.default_rng(777)
        m_bs, c_bs, rg_bs, rs_bs = [], [], [], []
        for _ in range(n_boot):
            sampled = rng_b.choice(uniq_ids, size=len(uniq_ids), replace=True)
            b_idx = np.concatenate([id_to_pos[g] for g in sampled])
            mb, cb, _, rgb, rsb, _, _ = stats_from_indices(b_idx)
            if np.isfinite(mb):
                m_bs.append(mb)
                c_bs.append(cb)
                rg_bs.append(rgb)
                rs_bs.append(rsb)

        # Effective shear info proxy: sum(R_i^2) / var(e) * f_pass
        pass_e = p_ns[g_key][mp_ns]
        std_e = float(np.std(pass_e)) if len(pass_e) > 5 else np.nan
        med_T = float(np.median(p_ns["T"][mp_ns])) if mp_ns.sum() > 0 else np.nan
        med_snr = float(np.median(p_ns["snr"][mp_ns])) if mp_ns.sum() > 0 else np.nan
        info_density = float(f_pass * (R_tot ** 2) / (std_e ** 2)) if (np.isfinite(std_e) and std_e > 0) else np.nan

        return {
            "n_objs": int(len(sub_rows)),
            "n_pass": int(mp_ns.sum()),
            "f_pass": float(f_pass),
            "m_1e3": float(m_val),
            "m_err_1e3": float(np.std(m_bs)) if len(m_bs) > 5 else np.nan,
            "c_1e4": float(c_val),
            "c_err_1e4": float(np.std(c_bs)) if len(c_bs) > 5 else np.nan,
            "c_orth_1e4": float(c_oth),
            "R_gamma": float(R_g),
            "R_S": float(R_s),
            "R_tot": float(R_tot),
            "med_T": med_T,
            "med_snr": med_snr,
            "std_e": std_e,
            "info_density": info_density,
        }

    overall = _eval_subset(rows)
    by_bin = {}
    for b_idx, (b_name, _, _) in enumerate(TOMO_BINS):
        b_rows = [r for r in rows if r[2] == b_idx]
        by_bin[b_name] = _eval_subset(b_rows)

    return {"overall": overall, "by_bin": by_bin}


def run_scenario(pool: Pool, cat: dict, name: str, cfg: dict, n_workers: int) -> dict:
    t0 = time.time()
    n_gal = cat["n_gal"]
    chunks = np.array_split(np.arange(n_gal), max(n_workers * 4, 4))
    tasks = [(c.tolist(), cfg) for c in chunks if len(c) > 0]
    nested = pool.map(_run_galaxy_chunk, tasks)
    rows = [r for part in nested for r in part]
    res = compute_shear_metrics(
        rows,
        shear_comp=cfg.get("shear_comp", 1),
        noisy=cfg.get("noisy", False),
        bin_weights=cat["bin_weights"],
    )
    dt = time.time() - t0
    ov = res["overall"]
    print(
        f"[{name:30s}] ({dt:5.1f}s) pass={ov['f_pass']*100:5.1f}% "
        f"m={ov['m_1e3']:+6.2f}±{ov['m_err_1e3']:4.2f} "
        f"c={ov['c_1e4']:+6.2f}±{ov['c_err_1e4']:4.2f} "
        f"R={ov['R_tot']:.4f} (Rg={ov['R_gamma']:.4f}, Rs={ov['R_S']:+.4f})",
        flush=True,
    )
    res["elapsed_s"] = round(dt, 2)
    res["cfg"] = cfg
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-gal", type=int, default=800)
    parser.add_argument("--n-workers", type=int, default=2)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "validation/results/joint_rz_morphology_psf.json",
    )
    args = parser.parse_args()

    print(f"Loading {args.n_gal} stratified Euclid Q1 EDF-N galaxies...", flush=True)
    cat = load_euclid_sample(args.n_gal)
    print(
        f"Loaded {cat['n_gal']} galaxies; Q1 bin counts={cat['bin_counts_q1']}",
        flush=True,
    )

    # Define the comprehensive scenario table
    scenarios = [
        # --- SUITE A: Baselines & r+z information gain ---
        ("A0_nl_r_only_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, r_only=True, mode="single", noisy=False)),
        ("A1_nl_rz_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", noisy=False)),
        ("A2_ny_r_only_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, r_only=True, mode="single", noisy=True)),
        ("A3_ny_rz_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", noisy=True)),

        # --- SUITE B: Astrophysical r-vs-z morphology mismatch (exact PSFs) ---
        ("B1_nl_achrom_bd", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=0.0, noisy=False)),
        ("B2_nl_narcissus_bd_m035", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.35, noisy=False)),
        ("B3_nl_strong_bd_m075", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, noisy=False)),
        ("B4_nl_twist30_bd_m075", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, pa_twist_sigma=30.0, noisy=False)),
        ("B5_nl_astro_off40_bd", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, astro_off_sigma=0.040, noisy=False)),
        ("B6_ny_narcissus_bd_m035", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.35, noisy=True)),
        ("B7_ny_strong_bd_m075", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, noisy=True)),
        ("B8_ny_twist30_bd_m075", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, pa_twist_sigma=30.0, noisy=True)),

        # --- SUITE C: Subaru HSC z PSF area error (-0.26% north, -1.0% outlier, +0.26% sign-flip) ---
        ("C1_nl_med_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", psf_z_area_err=-0.0026, noisy=False)),
        ("C2_nl_med_psf_p026_null", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", psf_z_area_err=+0.0026, noisy=False)),
        ("C3_nl_med_psf_m100", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", psf_z_area_err=-0.0100, noisy=False)),
        ("C4_nl_med_bd075_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=False)),
        ("C5_nl_goodz_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.60, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=False)),
        ("C6_nl_sharpz_psf_m026", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=False)),
        ("C7_nl_sharpz_psf_m100", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0100, noisy=False)),
        ("C8_ny_med_bd075_psf_m026", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=True)),
        ("C9_ny_sharpz_ctrl", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=0.0, noisy=True)),
        ("C10_ny_sharpz_psf_m026", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0026, noisy=True)),
        ("C11_ny_sharpz_psf_m100", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0100, noisy=True)),

        # --- SUITE D: Relative r-vs-z astrometric / WCS / DCR centroid offset ---
        ("D1_nl_iso_10mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.010, noisy=False)),
        ("D2_nl_iso_20mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.020, noisy=False)),
        ("D3_nl_iso_35mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.035, noisy=False)),
        ("D4_nl_iso_50mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.050, noisy=False)),
        ("D5_nl_sharpz_iso_35mas", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, iso_off_sigma=0.035, noisy=False)),
        ("D6_nl_coh_30mas_x_g1", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030, 0.0), shear_comp=1, noisy=False)),
        ("D7_nl_coh_30mas_x_g2", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030, 0.0), shear_comp=2, noisy=False)),
        ("D8_nl_coh_30mas_45deg_g1", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030 / np.sqrt(2), 0.030 / np.sqrt(2)), shear_comp=1, noisy=False)),
        ("D9_nl_coh_30mas_45deg_g2", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030 / np.sqrt(2), 0.030 / np.sqrt(2)), shear_comp=2, noisy=False)),
        ("D10_nl_coh_30mas_SHEARED_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", coh_off_xy=(0.030, 0.0), coh_sheared=True, shear_comp=1, noisy=False)),
        ("D11_ny_iso_20mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.020, noisy=True)),
        ("D12_ny_iso_35mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.035, noisy=True)),
        ("D13_ny_sharpz_iso_35mas", dict(fwhm_r=0.80, fwhm_z=0.55, mode="bd", delta_rz_mag=-0.75, iso_off_sigma=0.035, noisy=True)),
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
            # Save incrementally
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(results, indent=2))

    print(f"All {len(scenarios)} scenarios complete in {time.time()-t_start:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
