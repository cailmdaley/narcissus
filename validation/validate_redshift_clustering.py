"""Validation and 12-sky mock closure test for narcissus.redshift.redshift_clustering.

Supports `--part yaw` (head-to-head against `jlvdb/yet_another_wizz`),
`--part closure` (12-sky UNIONS-footprint mock closure + systematic ablations
+ DES Y6 low-reading diagnosis), or `--part all` (default).

Outputs:
  - `validation/results/redshift_clustering_yaw.json`, `docs/figures/redshift_clustering_yaw.png`
  - `validation/results/redshift_clustering_closure.json`, `docs/figures/wz_closure_bins.png`,
    `docs/figures/wz_systematics_ablations.png`
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import ducc0
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import clustering
from narcissus.redshift import redshift_clustering as wz

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
RESULTS_DIR = ROOT / "validation" / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


def make_tophat_shells(z_edges: np.ndarray, n_pts: int = 16) -> list[theory.RadialWindow]:
    return [
        theory.RadialWindow(
            za=jnp.linspace(float(z_edges[i]), float(z_edges[i + 1]), n_pts),
            wa=jnp.ones(n_pts, dtype=jnp.float64),
            zeff=float(0.5 * (z_edges[i] + z_edges[i + 1])),
        )
        for i in range(len(z_edges) - 1)
    ]


def make_cap_visibility(nside: int, area_deg2: float) -> np.ndarray:
    """Polar-cap binary HEALPix RING mask of target area in deg^2."""
    f_sky = area_deg2 / (4.0 * math.pi * (180.0 / math.pi) ** 2)
    theta_max = math.acos(1.0 - 2.0 * f_sky)
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = hb.pix2ang(np.arange(hb.npix(), dtype=np.int64))
    return (ang[:, 0] <= theta_max).astype(np.float64)


def run_yaw_comparison(num_threads: int = 8) -> dict:
    """Part A: Head-to-head check against jlvdb/yet_another_wizz on identical catalogues."""
    import treecorr
    import yaw
    from astropy.cosmology import FlatLambdaCDM

    print("=== Part A: Head-to-head against yet_another_wizz ===")
    # Use m_nu=0 so astropy FlatLambdaCDM and narcissus.cosmology.theory share identical chi(z)
    cosmo = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, sigma_8=0.811, A_s=None, m_nu=0.0
    )
    nside = 256
    lmax = 512
    z_edges = np.linspace(0.2, 1.2, 11)  # 10 slices of dz=0.10
    shells = make_tophat_shells(z_edges)
    cls = np.asarray(
        theory.shell_cls(cosmo, shells, lmax=lmax, matter_type="cb", method="limber"),
        dtype=np.float64,
    )
    gls = lognormal.solve_gaussian_spectra(cls, ncorr=1, nthreads=num_threads)
    variances = jnp.array([lognormal.cl2var(gls[s, s]) for s in range(len(shells))])
    n_lat = 2 * sht.nalm(lmax) - (lmax + 1)
    lat = jax.random.normal(jax.random.key(2026), (len(shells), n_lat))
    alms = lognormal.correlate_latents(gls, lat, lmax=lmax, ncorr=1)
    deltas = np.asarray(
        lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, nside, lmax=lmax, nthreads=num_threads
        ),
        dtype=np.float64,
    )

    vis = make_cap_visibility(nside, area_deg2=2500.0)
    z_g = np.linspace(0.2, 1.2, 401)
    nz_ref = np.ones_like(z_g)
    nz_unk = np.exp(-0.5 * ((z_g - 0.65) / 0.16) ** 2)
    nz_unk /= np.trapezoid(nz_unk, z_g)

    cat_ref = clustering.sample_galaxies(
        deltas, shells, z_g, nz_ref, ngal=0.008, key=jax.random.key(2027),
        bias=lambda z: 1.2 + 0.6 * z, visibility=vis,
    )
    cat_unk = clustering.sample_galaxies(
        deltas, shells, z_g, nz_unk, ngal=0.008, key=jax.random.key(2028),
        bias=lambda z: 1.1 + 0.5 * z, visibility=vis,
    )
    ra_rr, dec_rr, z_rr = clustering.sample_uniform_randoms(
        0.04, jax.random.key(2029), visibility=vis, z_nz=z_g, nz=nz_ref
    )
    ra_ru, dec_ru, _ = clustering.sample_uniform_randoms(
        0.04, jax.random.key(2030), visibility=vis
    )

    n_patch = 24
    base = treecorr.Catalog(
        ra=ra_rr, dec=dec_rr, ra_units="deg", dec_units="deg", npatch=n_patch,
        rng=np.random.default_rng(123),
    )
    pc = base.patch_centers
    p_rr = base.patch
    p_r = treecorr.Catalog(ra=cat_ref.ra, dec=cat_ref.dec, ra_units="deg", dec_units="deg", patch_centers=pc).patch
    p_u = treecorr.Catalog(ra=cat_unk.ra, dec=cat_unk.dec, ra_units="deg", dec_units="deg", patch_centers=pc).patch
    p_ru = treecorr.Catalog(ra=ra_ru, dec=dec_ru, ra_units="deg", dec_units="deg", patch_centers=pc).patch

    astropy_cosmo = FlatLambdaCDM(H0=100.0 * float(cosmo.h), Om0=float(cosmo.omega_m))
    scale_range = (2.0, 8.0)
    n_rad_bins = 25

    t0 = time.perf_counter()
    meas_ls = wz.measure_clustering_redshifts(
        cat_unk.ra, cat_unk.dec, cat_ref.ra, cat_ref.dec, cat_ref.z,
        ra_rr, dec_rr, z_edges, cosmo=cosmo, z_rand_ref=z_rr,
        ra_rand_unk=ra_ru, dec_rand_unk=dec_ru,
        scale_range=scale_range, scale_unit="pMpc", n_rad_bins=n_rad_bins,
        estimator="LS", weight_mode="pair", r_power=-1.0,
        patch_unk=p_u, patch_ref=p_r, patch_rand_ref=p_rr, patch_rand_unk=p_ru,
        bin_slop=0.0, num_threads=num_threads,
    )
    t_narc_ls = time.perf_counter() - t0

    meas_ls_slop = wz.measure_clustering_redshifts(
        cat_unk.ra, cat_unk.dec, cat_ref.ra, cat_ref.dec, cat_ref.z,
        ra_rr, dec_rr, z_edges, cosmo=cosmo, z_rand_ref=z_rr,
        ra_rand_unk=ra_ru, dec_rand_unk=dec_ru,
        scale_range=scale_range, scale_unit="pMpc", n_rad_bins=n_rad_bins,
        estimator="LS", weight_mode="pair", r_power=-1.0,
        patch_unk=p_u, patch_ref=p_r, patch_rand_ref=p_rr, patch_rand_unk=p_ru,
        bin_slop=0.01, num_threads=num_threads,
    )

    meas_dp = wz.measure_clustering_redshifts(
        cat_unk.ra, cat_unk.dec, cat_ref.ra, cat_ref.dec, cat_ref.z,
        ra_rr, dec_rr, z_edges, cosmo=cosmo, z_rand_ref=z_rr,
        scale_range=scale_range, scale_unit="pMpc", n_rad_bins=n_rad_bins,
        estimator="DP", weight_mode="pair", r_power=-1.0,
        patch_unk=p_u, patch_ref=p_r, patch_rand_ref=p_rr,
        bin_slop=0.0, num_threads=num_threads,
    )

    with tempfile.TemporaryDirectory() as tmp:
        import pyarrow as pa
        import pyarrow.parquet as pq

        tmp_p = Path(tmp)
        p_r_pq = tmp_p / "ref.parquet"
        p_rr_pq = tmp_p / "rand_ref.parquet"
        p_u_pq = tmp_p / "unk.parquet"
        p_ru_pq = tmp_p / "rand_unk.parquet"
        pq.write_table(pa.table({"ra": cat_ref.ra, "dec": cat_ref.dec, "z": cat_ref.z, "patch": p_r}), p_r_pq)
        pq.write_table(pa.table({"ra": ra_rr, "dec": dec_rr, "z": z_rr, "patch": p_rr}), p_rr_pq)
        pq.write_table(pa.table({"ra": cat_unk.ra, "dec": cat_unk.dec, "patch": p_u}), p_u_pq)
        pq.write_table(pa.table({"ra": ra_ru, "dec": dec_ru, "patch": p_ru}), p_ru_pq)

        # yaw uses multiprocessing fork when max_workers > 1, which deadlocks after JAX init
        cfg = yaw.Configuration.create(
            rmin=scale_range[0], rmax=scale_range[1], unit="Mpc",
            rweight=-1.0, resolution=n_rad_bins, edges=z_edges, closed="left",
            cosmology=astropy_cosmo, max_workers=1,
        )
        t0 = time.perf_counter()
        yc_r = yaw.Catalog.from_file(
            tmp_p / "r", p_r_pq,
            ra_name="ra", dec_name="dec", redshift_name="z", patch_name="patch",
            overwrite=True, max_workers=1,
        )
        yc_rr = yaw.Catalog.from_file(
            tmp_p / "rr", p_rr_pq,
            ra_name="ra", dec_name="dec", redshift_name="z", patch_name="patch",
            overwrite=True, max_workers=1,
        )
        yc_u = yaw.Catalog.from_file(
            tmp_p / "u", p_u_pq,
            ra_name="ra", dec_name="dec", patch_name="patch",
            overwrite=True, max_workers=1,
        )
        yc_ru = yaw.Catalog.from_file(
            tmp_p / "ru", p_ru_pq,
            ra_name="ra", dec_name="dec", patch_name="patch",
            overwrite=True, max_workers=1,
        )
        yc_cross_ls = yaw.crosscorrelate(cfg, yc_r, yc_u, ref_rand=yc_rr, unk_rand=yc_ru, max_workers=1)[0]
        yc_auto_ls = yaw.autocorrelate(cfg, yc_r, random=yc_rr, max_workers=1)[0]
        y_cross_ls = yc_cross_ls.sample()
        y_auto_ls = yc_auto_ls.sample()
        y_nz_ls = yaw.RedshiftData.from_corrdata(y_cross_ls, y_auto_ls)
        t_yaw_ls = time.perf_counter() - t0

        yc_cross_dp = yaw.crosscorrelate(cfg, yc_r, yc_u, ref_rand=yc_rr, max_workers=1)[0]
        y_cross_dp = yc_cross_dp.sample()

    # yaw RedshiftData computes w_sp / sqrt(dz^2 * w_ss) = w_ur / (dz * sqrt(w_rr))
    narc_yaw_nz = meas_ls.w_ur / (meas_ls.dz * np.sqrt(meas_ls.w_rr))
    narc_yaw_nz_jk = meas_ls.w_ur_jk / (meas_ls.dz[None, :] * np.sqrt(meas_ls.w_rr_jk))
    narc_yaw_nz_err = np.sqrt(np.diag(wz.jackknife_covariance(narc_yaw_nz_jk)))

    def _diff_stats(a: np.ndarray, b: np.ndarray, err: np.ndarray) -> dict:
        diff = a - b
        return {
            "max_abs_diff": float(np.max(np.abs(diff))),
            "rms_abs_diff": float(np.sqrt(np.mean(diff**2))),
            "max_rel_diff": float(np.max(np.abs(diff) / np.maximum(np.abs(b), 1e-6))),
            "max_diff_over_err": float(np.max(np.abs(diff) / np.maximum(err, 1e-12))),
        }

    out = {
        "config": {
            "nside": nside,
            "lmax": lmax,
            "area_deg2": 2500.0,
            "n_ref": int(cat_ref.size),
            "n_unk": int(cat_unk.size),
            "n_rand_ref": int(len(ra_rr)),
            "n_patch": n_patch,
            "scale_range_pMpc": list(scale_range),
            "n_rad_bins": n_rad_bins,
        },
        "z_mid": meas_ls.z_mid.tolist(),
        "LS_bin_slop_0": {
            "w_ur": _diff_stats(meas_ls.w_ur, y_cross_ls.data, y_cross_ls.error),
            "w_ur_err_rel_rms": float(np.sqrt(np.mean(((meas_ls.w_ur_err - y_cross_ls.error) / y_cross_ls.error) ** 2))),
            "w_rr": _diff_stats(meas_ls.w_rr, y_auto_ls.data, y_auto_ls.error),
            "w_rr_err_rel_rms": float(np.sqrt(np.mean(((meas_ls.w_rr_err - y_auto_ls.error) / y_auto_ls.error) ** 2))),
            "nz_yaw_def": _diff_stats(narc_yaw_nz, y_nz_ls.data, y_nz_ls.error),
            "nz_err_rel_rms": float(np.sqrt(np.mean(((narc_yaw_nz_err - y_nz_ls.error) / y_nz_ls.error) ** 2))),
        },
        "LS_bin_slop_0p01": {
            "w_ur": _diff_stats(meas_ls_slop.w_ur, y_cross_ls.data, y_cross_ls.error),
            "w_rr": _diff_stats(meas_ls_slop.w_rr, y_auto_ls.data, y_auto_ls.error),
        },
        "DP_bin_slop_0": {
            "w_ur": _diff_stats(meas_dp.w_ur, y_cross_dp.data, y_cross_dp.error),
            "w_ur_err_rel_rms": float(np.sqrt(np.mean(((meas_dp.w_ur_err - y_cross_dp.error) / y_cross_dp.error) ** 2))),
        },
        "timing_s": {"narcissus_ls_s": t_narc_ls, "yaw_ls_s": t_yaw_ls},
        "series": {
            "narcissus_w_ur_ls": meas_ls.w_ur.tolist(),
            "narcissus_w_ur_ls_err": meas_ls.w_ur_err.tolist(),
            "yaw_w_ur_ls": y_cross_ls.data.tolist(),
            "yaw_w_ur_ls_err": y_cross_ls.error.tolist(),
            "narcissus_w_rr_ls": meas_ls.w_rr.tolist(),
            "narcissus_w_rr_ls_err": meas_ls.w_rr_err.tolist(),
            "yaw_w_rr_ls": y_auto_ls.data.tolist(),
            "yaw_w_rr_ls_err": y_auto_ls.error.tolist(),
            "narcissus_nz": narc_yaw_nz.tolist(),
            "narcissus_nz_err": narc_yaw_nz_err.tolist(),
            "yaw_nz": y_nz_ls.data.tolist(),
            "yaw_nz_err": y_nz_ls.error.tolist(),
        },
    }
    (RESULTS_DIR / "redshift_clustering_yaw.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "series"}, indent=2))

    # Plot head-to-head comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    zm = meas_ls.z_mid
    dx = 0.008

    ax = axes[0]
    ax.errorbar(zm - dx, meas_ls.w_ur, yerr=meas_ls.w_ur_err, fmt="o", ms=4, color="C0", label="narcissus (TreeCorr)")
    ax.errorbar(zm + dx, y_cross_ls.data, yerr=y_cross_ls.error, fmt="s", ms=4, mfc="none", color="C1", label="yet_another_wizz")
    ax.axhline(0.0, color="0.5", ls=":")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$w_{ur}(z)$ (LS, 2–8 pMpc)")
    ax.set_title("Cross-correlation")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.errorbar(zm - dx, meas_ls.w_rr, yerr=meas_ls.w_rr_err, fmt="o", ms=4, color="C0", label="narcissus")
    ax.errorbar(zm + dx, y_auto_ls.data, yerr=y_auto_ls.error, fmt="s", ms=4, mfc="none", color="C1", label="yet_another_wizz")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$w_{rr}(z)$")
    ax.set_title("Reference auto-correlation")

    ax = axes[2]
    ax.errorbar(zm - dx, narc_yaw_nz, yerr=narc_yaw_nz_err, fmt="o", ms=4, color="C0", label="narcissus")
    ax.errorbar(zm + dx, y_nz_ls.data, yerr=y_nz_ls.error, fmt="s", ms=4, mfc="none", color="C1", label="yet_another_wizz")
    ax.axhline(0.0, color="0.5", ls=":")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$w_{ur} / (\Delta z \sqrt{w_{rr}})$")
    ax.set_title("Bias-corrected estimate")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "redshift_clustering_yaw.png", dpi=180)
    plt.close(fig)
    return out


def make_tomographic_nz_bins(z_grid: np.ndarray) -> list[dict]:
    """Four DES/UNIONS-like skewed tomographic source bins over z in [0.05, 1.45]."""
    specs = [
        {"name": "bin1", "z0": 0.28, "sig_lo": 0.08, "sig_hi": 0.14, "b0": 0.90, "mag_alpha": 0.7},
        {"name": "bin2", "z0": 0.50, "sig_lo": 0.10, "sig_hi": 0.17, "b0": 1.20, "mag_alpha": 1.4},
        {"name": "bin3", "z0": 0.74, "sig_lo": 0.11, "sig_hi": 0.19, "b0": 1.45, "mag_alpha": 2.0},
        {"name": "bin4", "z0": 0.96, "sig_lo": 0.12, "sig_hi": 0.21, "b0": 1.65, "mag_alpha": 2.4},
    ]
    bins = []
    for sp in specs:
        sig = np.where(z_grid < sp["z0"], sp["sig_lo"], sp["sig_hi"])
        nz = np.exp(-0.5 * ((z_grid - sp["z0"]) / sig) ** 2)
        # Taper cleanly inside shell support [0.05, 1.45]
        nz *= (z_grid >= 0.05) & (z_grid <= 1.45)
        nz /= np.trapezoid(nz, z_grid)
        z_mean = float(np.trapezoid(z_grid * nz, z_grid))
        z_std = float(np.sqrt(np.trapezoid(((z_grid - z_mean) ** 2) * nz, z_grid)))
        # Compute 1-99% quantile window (matching UNIONS nz-combine recipe)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (nz[:-1] + nz[1:]) * np.diff(z_grid))])
        cdf /= cdf[-1]
        z_q01 = float(np.interp(0.01, cdf, z_grid))
        z_q99 = float(np.interp(0.99, cdf, z_grid))
        bins.append(
            {
                **sp,
                "nz": nz,
                "z_mean_true": z_mean,
                "z_std_true": z_std,
                "z_q01": z_q01,
                "z_q99": z_q99,
            }
        )
    return bins


def run_closure_test(
    n_skies: int = 12,
    num_threads: int = 16,
    *,
    sky_start: int = 0,
    sky_end: int | None = None,
    chunk_out: Path | None = None,
) -> dict:
    """Part B: 12-sky UNIONS-footprint WZ closure test, ablations, and DES Y6 diagnosis."""
    import treecorr

    if sky_end is None:
        sky_end = n_skies
    print(f"=== Part B: UNIONS-footprint WZ closure test (skies {sky_start}..{sky_end - 1} of {n_skies}) ===", flush=True)
    t_start = time.perf_counter()

    nside = 1024
    lmax = 2048
    area_deg2 = 4800.0  # UNIONS footprint
    cosmo = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, sigma_8=0.811, A_s=None, m_nu=0.06
    )

    # 28 tophat shells of width 0.05 from z=0.05 to 1.45
    z_shell_edges = np.round(np.linspace(0.05, 1.45, 29), 4)
    shells = make_tophat_shells(z_shell_edges)
    n_shells = len(shells)

    # Reference spectroscopic slices: 24 slices from z=0.10 to 1.30 (dz=0.05)
    z_ref_edges = np.round(np.linspace(0.10, 1.30, 25), 4)
    z_grid = np.linspace(0.0, 1.50, 301)

    print("Computing theory shell_cls and Gaussian spectra...", flush=True)
    cls_matter = np.asarray(
        theory.shell_cls(cosmo, shells, lmax=lmax, matter_type="cb", method="limber"),
        dtype=np.float64,
    )
    gls = lognormal.solve_gaussian_spectra(cls_matter, ncorr=1, nthreads=num_threads)
    variances = jnp.array([lognormal.cl2var(gls[s, s]) for s in range(n_shells)])
    z_eff = jnp.array([s.zeff for s in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi_dimless = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
    h_over_h0 = theory.hubble_e(cosmo, z_eff)

    vis = make_cap_visibility(nside, area_deg2=area_deg2)
    bins = make_tomographic_nz_bins(z_grid)
    n_bins = len(bins)

    # Reference sample: uniform in z in [0.10, 1.30], realistic evolving bias b_r(z) = 1.2 + 0.7 z
    nz_ref = ((z_grid >= 0.10) & (z_grid <= 1.30)).astype(np.float64)
    nz_ref /= np.trapezoid(nz_ref, z_grid)
    b_ref_fn = lambda z: 1.2 + 0.7 * z

    # Scale cuts: DES Y6 (1.5-5 cMpc) and UNIONS (5-15 cMpc)
    scale_des = (1.5, 5.0)
    scale_unions = (5.0, 15.0)

    # Precompute forward operators:
    #   - exact mock-matched (nonlinear Halofit + lmax=2048 + nside_pixwin=1024)
    #   - continuous Halofit (no lmax/pixwin)
    #   - linear P(k) (to quantify nonlinear w_mm(z) mismatch!)
    print("Precomputing WZ forward operators...", flush=True)
    ops_des = wz.build_wz_operators(
        cosmo, z_ref_edges, z_grid, scale_range=scale_des, scale_unit="cMpc",
        n_rad_bins=10, weight_mode="bin", r_power=-1.0,
        nonlinear=True, matter_type="cb", lmax=lmax, nside_pixwin=nside,
    )
    ops_des_cont = wz.build_wz_operators(
        cosmo, z_ref_edges, z_grid, scale_range=scale_des, scale_unit="cMpc",
        n_rad_bins=10, weight_mode="bin", r_power=-1.0,
        nonlinear=True, matter_type="cb",
    )
    ops_des_lin = wz.build_wz_operators(
        cosmo, z_ref_edges, z_grid, scale_range=scale_des, scale_unit="cMpc",
        n_rad_bins=10, weight_mode="bin", r_power=-1.0,
        nonlinear=False, matter_type="cb", lmax=lmax, nside_pixwin=nside,
    )
    ops_unions = wz.build_wz_operators(
        cosmo, z_ref_edges, z_grid, scale_range=scale_unions, scale_unit="cMpc",
        n_rad_bins=10, weight_mode="bin", r_power=-1.0,
        nonlinear=True, matter_type="cb", lmax=lmax, nside_pixwin=nside,
    )
    ops_unions_lin = wz.build_wz_operators(
        cosmo, z_ref_edges, z_grid, scale_range=scale_unions, scale_unit="cMpc",
        n_rad_bins=10, weight_mode="bin", r_power=-1.0,
        nonlinear=False, matter_type="cb", lmax=lmax, nside_pixwin=nside,
    )

    # Build 2 smooth PCA/derivative modes per bin for mode-amplitude closure check
    bin_modes = []
    for b in bins:
        d1 = np.gradient(b["nz"], z_grid)
        d2 = np.gradient(d1, z_grid)
        # Scale so unit amplitude shifts <z> by ~0.04 and width by ~10%
        m1 = -0.04 * d1
        m2 = 0.003 * d2
        bin_modes.append(np.stack([m1, m2], axis=0))

    # Shared high-density angular randoms (same footprint for every sky; 64 k-means patches)
    print(f"Operators ready in {time.perf_counter() - t_start:.1f} s; building randoms & patches...", flush=True)
    n_patch = 64
    ra_rand, dec_rand, _ = clustering.sample_uniform_randoms(
        0.005, jax.random.key(9999), visibility=vis
    )
    base_rand = treecorr.Catalog(
        ra=ra_rand, dec=dec_rand, ra_units="deg", dec_units="deg",
        npatch=n_patch, rng=np.random.default_rng(42),
    )
    patch_centers = base_rand.patch_centers
    patch_rand = base_rand.patch

    def assign_patches(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        return treecorr.Catalog(
            ra=ra, dec=dec, ra_units="deg", dec_units="deg", patch_centers=patch_centers
        ).patch

    def reweight_measurement_wmm(
        meas: wz.ClusteringMeasurement, w_mm_new: np.ndarray
    ) -> wz.ClusteringMeasurement:
        """Recompute nz_bias & its jackknife covariance using a specified w_mm(z) array."""
        assert meas.w_rr is not None and meas.w_rr_jk is not None
        b_r = np.sqrt(np.maximum(meas.w_rr * meas.dz / w_mm_new, 0.0))
        denom = np.sqrt(np.where(meas.w_rr > 0.0, meas.w_rr * meas.dz * w_mm_new, np.nan))
        denom_jk = np.sqrt(
            np.where(meas.w_rr_jk > 0.0, meas.w_rr_jk * meas.dz[None, :] * w_mm_new[None, :], np.nan)
        )
        nz_b = meas.w_ur / denom
        nz_b_jk = meas.w_ur_jk / denom_jk
        nz_b_cov = wz.jackknife_covariance(nz_b_jk)
        nz_b_err = np.sqrt(np.maximum(np.diag(nz_b_cov), 0.0))
        return wz.ClusteringMeasurement(
            z_edges=meas.z_edges, z_mid=meas.z_mid, dz=meas.dz,
            w_ur=meas.w_ur, w_ur_err=meas.w_ur_err, w_ur_cov=meas.w_ur_cov, w_ur_jk=meas.w_ur_jk,
            w_rr=meas.w_rr, w_rr_err=meas.w_rr_err, w_rr_jk=meas.w_rr_jk,
            w_mm=w_mm_new, b_r=b_r,
            nz_bias=nz_b, nz_bias_err=nz_b_err, nz_bias_cov=nz_b_cov, nz_bias_jk=nz_b_jk,
            scale_range=meas.scale_range, scale_unit=meas.scale_unit,
            estimator=meas.estimator, weight_mode=meas.weight_mode,
            r_power=meas.r_power, n_patch=meas.n_patch,
        )

    # Storage for per-sky fit results
    # 1. Baseline 4 bins (alpha_true=1.0, realistic source mag ON)
    rec = {
        "baseline_des_full": [[] for _ in range(n_bins)],            # DES Y6 marg (b(z)+mag), 1.5-5 cMpc, diag JK cov
        "baseline_des_fullcov_hartlap": [[] for _ in range(n_bins)], # Full 64-patch JK cov + Hartlap
        "baseline_des_fullcov_nohartlap": [[] for _ in range(n_bins)], # Full 64-patch JK cov, no Hartlap
        "baseline_des_modes": [[] for _ in range(n_bins)],           # Mode amplitudes marg (b(z)+mag), 1.5-5 cMpc
        "baseline_unions_full": [[] for _ in range(n_bins)],         # DES Y6 marg (b(z)+mag), 5-15 cMpc
        "baseline_des_nomag_fit": [[] for _ in range(n_bins)],       # Same mag-ON mock, fit WITHOUT mag
        "baseline_unions_nomag_fit": [[] for _ in range(n_bins)],
        "baseline_des_unions_recipe": [[] for _ in range(n_bins)],   # UNIONS clustering-alone recipe on 1.5-5 cMpc
        "baseline_unions_recipe": [[] for _ in range(n_bins)],       # UNIONS clustering-alone recipe on 5-15 cMpc
        "baseline_des_nowmm": [[] for _ in range(n_bins)],           # Omitting w_mm(z) (w_ur/sqrt(w_rr)) on 1.5-5 cMpc
        "baseline_des_linwmm": [[] for _ in range(n_bins)],          # Using linear P(k) w_mm on 1.5-5 cMpc
        "baseline_des_contwmm": [[] for _ in range(n_bins)],         # Using continuous Halofit w_mm (no pixwin) on 1.5-5 cMpc
        "nomag_mock_des_full": [[] for _ in range(n_bins)],          # Mock with mag OFF, full fit
        "nomag_mock_des_nomag_fit": [[] for _ in range(n_bins)],
        # Bias evolution ablation on bins 2 & 3 (index 1, 2): alpha_true in {-0.5, 0.0, 1.0, 2.0}
        "bias_ablation": {
            str(a): {
                "bin2_fixed0": [], "bin2_unions_a1": [], "bin2_marg": [],
                "bin3_fixed0": [], "bin3_unions_a1": [], "bin3_marg": [],
            }
            for a in (-0.5, 0.0, 1.0, 2.0)
        },
        # Reference ELG magnification (alpha_r=2.2 for z>0.8) on bins 2 & 3
        "elg_ref_mag": {
            "bin2_nomag_fit": [], "bin2_marg_with_cmagr": [],
            "bin3_nomag_fit": [], "bin3_marg_with_cmagr": [],
        },
        # Combined DES Y6 diagnosis: flat source bias (alpha_true=0) + realistic source mag ON
        "flatbias_mag": {
            "bin2_unions_recipe": [], "bin2_unions_nowmm": [], "bin2_full_marg": [],
            "bin3_unions_recipe": [], "bin3_unions_nowmm": [], "bin3_full_marg": [],
        },
    }

    ngal_ref = 0.020   # ~346k ref galaxies across 24 slices (~14.4k/slice) over 4800 deg^2
    ngal_unk = 0.012   # ~207k unk galaxies per bin over 4800 deg^2
    nalm = sht.nalm(lmax)
    n_lat = 2 * nalm - (lmax + 1)

    w_mm_des_np = np.asarray(ops_des.w_mm_slice, dtype=np.float64)
    w_mm_des_cont_np = np.asarray(ops_des_cont.w_mm_slice, dtype=np.float64)
    w_mm_des_lin_np = np.asarray(ops_des_lin.w_mm_slice, dtype=np.float64)
    w_mm_unions_np = np.asarray(ops_unions.w_mm_slice, dtype=np.float64)
    w_mm_flat_np = np.ones_like(w_mm_des_np)

    def _fit_record(fit: wz.ShiftStretchFit, z_true: float) -> dict:
        return {
            "z_mean_post": fit.z_mean_post,
            "z_mean_std": fit.z_mean_std,
            "dz": fit.z_mean_post - z_true,
            "pull": (fit.z_mean_post - z_true) / max(fit.z_mean_std, 1e-12),
        }

    for i_sky in range(sky_start, sky_end):
        t_sky = time.perf_counter()
        k_sky = jax.random.key(50000 + i_sky * 100)
        k_lat, k_ref, k_ref_elg = jax.random.split(k_sky, 3)

        latents = jax.random.normal(k_lat, (n_shells, n_lat))
        alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=1)
        deltas = np.asarray(
            lognormal.gaussian_alms_to_lognormal_shells(
                alms, variances, nside, lmax=lmax, nthreads=num_threads
            ),
            dtype=np.float64,
        )
        kappa = np.asarray(
            lensing.born_convergence(
                jnp.asarray(deltas), z_eff, w_lens, chi_dimless, h_over_h0, cosmo.omega_m
            ),
            dtype=np.float64,
        )

        # Sample baseline reference catalogue (alpha_r = 1 -> no ref magnification)
        cat_ref = clustering.sample_galaxies(
            deltas, shells, z_grid, nz_ref, ngal=ngal_ref, key=k_ref,
            bias=b_ref_fn, bias_model="linear", visibility=vis,
        )
        p_ref = assign_patches(cat_ref.ra, cat_ref.dec)

        # Sample ELG-like magnified reference catalogue (alpha_r = 2.2 for z > 0.8)
        cat_ref_elg = clustering.sample_galaxies(
            deltas, shells, z_grid, nz_ref, ngal=ngal_ref, key=k_ref_elg,
            bias=b_ref_fn, bias_model="linear",
            kappa_shells=kappa,
            mag_alpha=lambda z: np.where(z > 0.8, 2.2, 1.0),
            visibility=vis,
        )
        p_ref_elg = assign_patches(cat_ref_elg.ra, cat_ref_elg.dec)
        c_mag_r_elg = np.where(np.asarray(ops_des.z_mid) > 0.8, 2.0 * (2.2 - 1.0), 0.0)

        # Measure w_rr ONCE per scale cut for this sky (reused across all 4 bins!)
        # Actually measure_clustering_redshifts computes w_rr for bin 0, then we can reuse w_rr for bins 1..3!
        w_rr_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def measure_bin(
            cat_u: clustering.GalaxyCatalog,
            scale_range: tuple[float, float],
            w_mm_arr: np.ndarray,
            cache_key: str,
            use_elg_ref: bool = False,
        ) -> wz.ClusteringMeasurement:
            p_u = assign_patches(cat_u.ra, cat_u.dec)
            c_r = cat_ref_elg if use_elg_ref else cat_ref
            pr = p_ref_elg if use_elg_ref else p_ref
            need_auto = cache_key not in w_rr_cache
            m = wz.measure_clustering_redshifts(
                cat_u.ra, cat_u.dec, c_r.ra, c_r.dec, c_r.z,
                ra_rand, dec_rand, z_ref_edges,
                cosmo=cosmo, scale_range=scale_range, scale_unit="cMpc",
                n_rad_bins=10, estimator="DP", weight_mode="bin", r_power=-1.0,
                compute_ref_auto=need_auto,
                patch_unk=p_u, patch_ref=pr, patch_rand_ref=patch_rand,
                bin_slop=0.1, num_threads=num_threads,
            )
            if need_auto:
                assert m.w_rr is not None and m.w_rr_jk is not None
                w_rr_cache[cache_key] = (m.w_rr, m.w_rr_jk)
            else:
                w_rr_c, w_rr_jk_c = w_rr_cache[cache_key]
                m = wz.ClusteringMeasurement(
                    z_edges=m.z_edges, z_mid=m.z_mid, dz=m.dz,
                    w_ur=m.w_ur, w_ur_err=m.w_ur_err, w_ur_cov=m.w_ur_cov, w_ur_jk=m.w_ur_jk,
                    w_rr=w_rr_c, w_rr_err=np.sqrt(np.diag(wz.jackknife_covariance(w_rr_jk_c))),
                    w_rr_jk=w_rr_jk_c, w_mm=None, b_r=None,
                    nz_bias=None, nz_bias_err=None, nz_bias_cov=None, nz_bias_jk=None,
                    scale_range=m.scale_range, scale_unit=m.scale_unit,
                    estimator=m.estimator, weight_mode=m.weight_mode,
                    r_power=m.r_power, n_patch=m.n_patch,
                )
            return reweight_measurement_wmm(m, w_mm_arr)

        for b_idx, b in enumerate(bins):
            k_b = jax.random.fold_in(k_sky, 10 + b_idx)
            k_base, k_nomag = jax.random.split(k_b)
            z_piv = b["z_mean_true"]
            b_fn_base = lambda z, b0=b["b0"], zp=z_piv: b0 * ((1.0 + z) / (1.0 + zp)) ** 1.0

            # UNIONS nz-combine window: 1-99% quantile +/- 0.15
            win_mask = (np.asarray(ops_des.z_mid) >= b["z_q01"] - 0.15) & (
                np.asarray(ops_des.z_mid) <= b["z_q99"] + 0.15
            )

            # Baseline sample: alpha_true=1.0, realistic source magnification ON
            cat_base = clustering.sample_galaxies(
                deltas, shells, z_grid, b["nz"], ngal=ngal_unk, key=k_base,
                bias=b_fn_base, bias_model="linear",
                kappa_shells=kappa, mag_alpha=b["mag_alpha"], visibility=vis,
            )
            t_b0 = time.perf_counter()
            m_des = measure_bin(cat_base, scale_des, w_mm_des_np, "des_base")
            m_uni = measure_bin(cat_base, scale_unions, w_mm_unions_np, "unions_base")
            t_b_pair = time.perf_counter() - t_b0

            # 1a. Full DES Y6 marginalised likelihood on 1.5-5 cMpc (mock-matched w_mm, diag JK cov)
            fit_full = wz.fit_nz_shift_stretch(
                m_des, ops_des, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=True,
            )
            rec["baseline_des_full"][b_idx].append(_fit_record(fit_full, z_piv))

            # 1a-cov. Full 64-patch covariance comparison (with and without Hartlap)
            fit_fc_h = wz.fit_nz_shift_stretch(
                m_des, ops_des, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=False, hartlap=True,
            )
            rec["baseline_des_fullcov_hartlap"][b_idx].append(_fit_record(fit_fc_h, z_piv))
            fit_fc_nh = wz.fit_nz_shift_stretch(
                m_des, ops_des, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=False, hartlap=False,
            )
            rec["baseline_des_fullcov_nohartlap"][b_idx].append(_fit_record(fit_fc_nh, z_piv))

            # 1b. Mode-amplitude fit on 1.5-5 cMpc
            mfit = wz.fit_nz_modes(
                m_des, ops_des, b["nz"], bin_modes[b_idx],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                u_prior_std=2.0, diagonal_cov=True,
            )
            rec["baseline_des_modes"][b_idx].append(
                {
                    "z_mean_post": mfit.z_mean_post,
                    "z_mean_std": mfit.z_mean_std,
                    "dz": mfit.z_mean_post - z_piv,
                    "pull": (mfit.z_mean_post - z_piv) / max(mfit.z_mean_std, 1e-12),
                }
            )

            # 1c. Full DES Y6 marginalised likelihood on 5-15 cMpc
            fit_uni = wz.fit_nz_shift_stretch(
                m_uni, ops_unions, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=True,
            )
            rec["baseline_unions_full"][b_idx].append(_fit_record(fit_uni, z_piv))

            # 2. Same mag-ON mock, fit WITHOUT magnification (full slice range)
            fit_nomag_d = wz.fit_nz_shift_stretch(
                m_des, ops_des, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=False,
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=True,
            )
            rec["baseline_des_nomag_fit"][b_idx].append(_fit_record(fit_nomag_d, z_piv))

            fit_nomag_u = wz.fit_nz_shift_stretch(
                m_uni, ops_unions, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=False,
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=True,
            )
            rec["baseline_unions_nomag_fit"][b_idx].append(_fit_record(fit_nomag_u, z_piv))

            # 3. Exact UNIONS clustering-alone recipe (shift sig=0.1, ln-stretch sig=0.2,
            #    alpha=1+-1, window=1-99% +- 0.15, no magnification)
            fit_ur_des = wz.fit_nz_shift_stretch(
                m_des, ops_des, b["nz"], slice_mask=win_mask,
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=False,
                dz_prior=(0.0, 0.10), ln_stretch_prior=(0.0, 0.20),
                diagonal_cov=True,
            )
            rec["baseline_des_unions_recipe"][b_idx].append(_fit_record(fit_ur_des, z_piv))

            fit_ur_uni = wz.fit_nz_shift_stretch(
                m_uni, ops_unions, b["nz"], slice_mask=win_mask,
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=False,
                dz_prior=(0.0, 0.10), ln_stretch_prior=(0.0, 0.20),
                diagonal_cov=True,
            )
            rec["baseline_unions_recipe"][b_idx].append(_fit_record(fit_ur_uni, z_piv))

            # 4. w_mm(z) mismatch checks on 1.5-5 cMpc:
            #    (a) omitting sqrt(w_mm(z)) (i.e. raw w_ur/sqrt(dz w_rr) = yaw without w_mm)
            m_des_nowmm = reweight_measurement_wmm(m_des, w_mm_flat_np)
            fit_nowmm = wz.fit_nz_shift_stretch(
                m_des_nowmm, ops_des, b["nz"], slice_mask=win_mask,
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=False,
                dz_prior=(0.0, 0.10), ln_stretch_prior=(0.0, 0.20),
                diagonal_cov=True,
            )
            rec["baseline_des_nowmm"][b_idx].append(_fit_record(fit_nowmm, z_piv))

            #    (b) linear P(k) w_mm instead of nonlinear Halofit
            m_des_lin = reweight_measurement_wmm(m_des, w_mm_des_lin_np)
            fit_lin = wz.fit_nz_shift_stretch(
                m_des_lin, ops_des_lin, b["nz"], slice_mask=win_mask,
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=False,
                dz_prior=(0.0, 0.10), ln_stretch_prior=(0.0, 0.20),
                diagonal_cov=True,
            )
            rec["baseline_des_linwmm"][b_idx].append(_fit_record(fit_lin, z_piv))

            #    (c) continuous Halofit w_mm (ignoring mock pixel window/lmax)
            m_des_cont = reweight_measurement_wmm(m_des, w_mm_des_cont_np)
            fit_cont = wz.fit_nz_shift_stretch(
                m_des_cont, ops_des_cont, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=True,
            )
            rec["baseline_des_contwmm"][b_idx].append(_fit_record(fit_cont, z_piv))

            # 5. Magnification-OFF mock (alpha_u = 1.0)
            cat_nomag = clustering.sample_galaxies(
                deltas, shells, z_grid, b["nz"], ngal=ngal_unk, key=k_nomag,
                bias=b_fn_base, bias_model="linear", visibility=vis,
            )
            m_nm = measure_bin(cat_nomag, scale_des, w_mm_des_np, "des_base")
            fit_nm_full = wz.fit_nz_shift_stretch(
                m_nm, ops_des, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=True,
            )
            rec["nomag_mock_des_full"][b_idx].append(_fit_record(fit_nm_full, z_piv))
            fit_nm_nm = wz.fit_nz_shift_stretch(
                m_nm, ops_des, b["nz"],
                bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                include_magnification=False,
                dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                diagonal_cov=True,
            )
            rec["nomag_mock_des_nomag_fit"][b_idx].append(_fit_record(fit_nm_nm, z_piv))

            # 6. Detailed bias-evolution, ELG-ref-mag, and combined flat-bias+mag ablations on bins 2 and 3
            if b_idx in (1, 2):
                btag = f"bin{b_idx + 1}"
                # ELG ref magnification check (using baseline source bin with mag ON)
                m_elg = measure_bin(cat_base, scale_des, w_mm_des_np, "des_elg", use_elg_ref=True)
                f_elg_nm = wz.fit_nz_shift_stretch(
                    m_elg, ops_des, b["nz"], slice_mask=win_mask,
                    bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                    include_magnification=False,
                    dz_prior=(0.0, 0.10), ln_stretch_prior=(0.0, 0.20),
                    diagonal_cov=True,
                )
                f_elg_m = wz.fit_nz_shift_stretch(
                    m_elg, ops_des, b["nz"],
                    bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                    include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                    c_mag_r=c_mag_r_elg,
                    dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                    diagonal_cov=True,
                )
                rec["elg_ref_mag"][f"{btag}_nomag_fit"].append(_fit_record(f_elg_nm, z_piv))
                rec["elg_ref_mag"][f"{btag}_marg_with_cmagr"].append(_fit_record(f_elg_m, z_piv))

                # Combined flat-bias (alpha_true=0) + realistic source magnification ON
                k_fm = jax.random.fold_in(k_b, 90)
                cat_fm = clustering.sample_galaxies(
                    deltas, shells, z_grid, b["nz"], ngal=ngal_unk, key=k_fm,
                    bias=b["b0"], bias_model="linear",
                    kappa_shells=kappa, mag_alpha=b["mag_alpha"], visibility=vis,
                )
                m_fm = measure_bin(cat_fm, scale_des, w_mm_des_np, "des_base")
                m_fm_nowmm = reweight_measurement_wmm(m_fm, w_mm_flat_np)
                f_fm_ur = wz.fit_nz_shift_stretch(
                    m_fm, ops_des, b["nz"], slice_mask=win_mask,
                    bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                    include_magnification=False,
                    dz_prior=(0.0, 0.10), ln_stretch_prior=(0.0, 0.20),
                    diagonal_cov=True,
                )
                f_fm_nw = wz.fit_nz_shift_stretch(
                    m_fm_nowmm, ops_des, b["nz"], slice_mask=win_mask,
                    bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                    include_magnification=False,
                    dz_prior=(0.0, 0.10), ln_stretch_prior=(0.0, 0.20),
                    diagonal_cov=True,
                )
                f_fm_full = wz.fit_nz_shift_stretch(
                    m_fm, ops_des, b["nz"],
                    bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(0.0, 2.5),
                    include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                    dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                    diagonal_cov=True,
                )
                rec["flatbias_mag"][f"{btag}_unions_recipe"].append(_fit_record(f_fm_ur, z_piv))
                rec["flatbias_mag"][f"{btag}_unions_nowmm"].append(_fit_record(f_fm_nw, z_piv))
                rec["flatbias_mag"][f"{btag}_full_marg"].append(_fit_record(f_fm_full, z_piv))

                # Bias slope ablation: alpha_true in {-0.5, 0.0, 1.0, 2.0} (with mag OFF so pure b(z) effect is isolated)
                for a_idx, a_true in enumerate((-0.5, 0.0, 1.0, 2.0)):
                    if a_true == 1.0:
                        m_a = m_nm
                    else:
                        k_a = jax.random.fold_in(k_b, 50 + a_idx)
                        b_fn_a = lambda z, b0=b["b0"], zp=z_piv, at=a_true: b0 * ((1.0 + z) / (1.0 + zp)) ** at
                        cat_a = clustering.sample_galaxies(
                            deltas, shells, z_grid, b["nz"], ngal=ngal_unk, key=k_a,
                            bias=b_fn_a, bias_model="linear", visibility=vis,
                        )
                        m_a = measure_bin(cat_a, scale_des, w_mm_des_np, "des_base")

                    f_fix0 = wz.fit_nz_shift_stretch(
                        m_a, ops_des, b["nz"], slice_mask=win_mask,
                        bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(0.0, 0.0),
                        include_magnification=False,
                        dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                        diagonal_cov=True,
                    )
                    f_u1 = wz.fit_nz_shift_stretch(
                        m_a, ops_des, b["nz"], slice_mask=win_mask,
                        bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(1.0, 1.0),
                        include_magnification=False,
                        dz_prior=(0.0, 0.10), ln_stretch_prior=(0.0, 0.20),
                        diagonal_cov=True,
                    )
                    f_marg = wz.fit_nz_shift_stretch(
                        m_a, ops_des, b["nz"],
                        bias_model="powerlaw", z_pivot=z_piv, alpha_prior=(0.0, 2.5),
                        include_magnification=True, c_mag_u_prior=(0.0, 4.0),
                        dz_prior=(0.0, 0.15), ln_stretch_prior=(0.0, 0.25),
                        diagonal_cov=True,
                    )
                    rec["bias_ablation"][str(a_true)][f"{btag}_fixed0"].append(_fit_record(f_fix0, z_piv))
                    rec["bias_ablation"][str(a_true)][f"{btag}_unions_a1"].append(_fit_record(f_u1, z_piv))
                    rec["bias_ablation"][str(a_true)][f"{btag}_marg"].append(_fit_record(f_marg, z_piv))

            if i_sky == 0:
                print(
                    f"  Sky 1 bin {b_idx + 1}: base_pairs={t_b_pair:.1f}s total_bin={time.perf_counter() - t_b0:.1f}s",
                    flush=True,
                )

        print(f"Sky {i_sky + 1}/{n_skies} done in {time.perf_counter() - t_sky:.1f} s", flush=True)

    meta = {
        "config": {
            "n_skies": sky_end - sky_start,
            "sky_start": sky_start,
            "sky_end": sky_end,
            "nside": nside,
            "lmax": lmax,
            "area_deg2": area_deg2,
            "n_shells": n_shells,
            "n_ref_slices": len(z_ref_edges) - 1,
            "n_patch": n_patch,
            "ngal_ref_arcmin2": ngal_ref,
            "ngal_unk_per_bin_arcmin2": ngal_unk,
            "scale_des_cMpc": list(scale_des),
            "scale_unions_cMpc": list(scale_unions),
            "total_wall_s": time.perf_counter() - t_start,
        },
        "bins": [
            {
                "name": b["name"],
                "z_mean_true": b["z_mean_true"],
                "z_std_true": b["z_std_true"],
                "b0": b["b0"],
                "mag_alpha": b["mag_alpha"],
                "c_mag_u": 2.0 * (b["mag_alpha"] - 1.0),
            }
            for b in bins
        ],
    }

    if chunk_out is not None:
        chunk_out.parent.mkdir(parents=True, exist_ok=True)
        chunk_out.write_text(json.dumps({"meta": meta, "rec": rec}, indent=2) + "\n")
        print(f"Saved raw chunk ({sky_start}..{sky_end - 1}) to {chunk_out}", flush=True)
        return {"meta": meta, "rec": rec}

    return finalize_closure_summary(meta, rec)


def finalize_closure_summary(meta: dict, rec: dict) -> dict:
    """Aggregate per-sky fit records, write closure JSON, and plot figures."""
    n_bins = len(meta["bins"])

    def summarize_list(items: list[dict]) -> dict:
        dzs = np.array([x["dz"] for x in items])
        stds = np.array([x["z_mean_std"] for x in items])
        pulls = np.array([x["pull"] for x in items])
        z_posts = np.array([x["z_mean_post"] for x in items])
        n = len(dzs)
        ddof = 1 if n > 1 else 0
        return {
            "n_skies": n,
            "mean_z_post": float(np.mean(z_posts)),
            "mean_dz": float(np.mean(dzs)),
            "se_mean_dz": float(np.std(dzs, ddof=ddof) / np.sqrt(n)),
            "mock_scatter": float(np.std(dzs, ddof=ddof)),
            "mean_post_std": float(np.mean(stds)),
            "scatter_over_post_std": float(np.std(dzs, ddof=ddof) / max(np.mean(stds), 1e-12)),
            "mean_pull": float(np.mean(pulls)),
            "rms_pull": float(np.sqrt(np.mean(pulls**2))),
            "dz_per_sky": dzs.tolist(),
            "std_per_sky": stds.tolist(),
        }

    summary = {"config": meta["config"], "bins": meta["bins"]}
    for key in (
        "baseline_des_full",
        "baseline_des_fullcov_hartlap",
        "baseline_des_fullcov_nohartlap",
        "baseline_des_modes",
        "baseline_unions_full",
        "baseline_des_nomag_fit",
        "baseline_unions_nomag_fit",
        "baseline_des_unions_recipe",
        "baseline_unions_recipe",
        "baseline_des_nowmm",
        "baseline_des_linwmm",
        "baseline_des_contwmm",
        "nomag_mock_des_full",
        "nomag_mock_des_nomag_fit",
    ):
        summary[key] = [summarize_list(rec[key][b_idx]) for b_idx in range(n_bins)]

    summary["bias_ablation"] = {
        a: {k: summarize_list(v) for k, v in d.items()} for a, d in rec["bias_ablation"].items()
    }
    summary["elg_ref_mag"] = {k: summarize_list(v) for k, v in rec["elg_ref_mag"].items()}
    summary["flatbias_mag"] = {k: summarize_list(v) for k, v in rec["flatbias_mag"].items()}

    out_path = RESULTS_DIR / "redshift_clustering_closure.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved closure summary to {out_path} ({summary['config']['total_wall_s']:.1f} s)")

    # Print compact headline table
    print("\n=== Closure headline: mean(z_post - z_true) +- SE (mock scatter / mean post std) ===")
    for key in (
        "baseline_des_full",
        "baseline_des_fullcov_hartlap",
        "baseline_des_fullcov_nohartlap",
        "baseline_des_modes",
        "baseline_unions_full",
        "baseline_des_nomag_fit",
        "baseline_des_unions_recipe",
        "baseline_des_nowmm",
        "baseline_des_linwmm",
        "nomag_mock_des_full",
    ):
        row = " | ".join(
            f"{s['mean_dz']:+.4f}±{s['se_mean_dz']:.4f} (r={s['scatter_over_post_std']:.2f})"
            for s in summary[key]
        )
        print(f"{key:30s}: {row}")

    plot_closure_figures(summary)
    return summary


def merge_closure_chunks(chunk_paths: list[Path]) -> dict:
    """Merge per-sky raw chunk JSONs into the combined 12-sky closure summary and plots."""
    chunks = [json.loads(p.read_text()) for p in chunk_paths]
    meta = json.loads(json.dumps(chunks[0]["meta"]))
    rec = json.loads(json.dumps(chunks[0]["rec"]))
    total_wall = chunks[0]["meta"]["config"]["total_wall_s"]
    n_bins = len(meta["bins"])
    for ch in chunks[1:]:
        total_wall += ch["meta"]["config"]["total_wall_s"]
        r = ch["rec"]
        for k, v in r.items():
            if isinstance(v, list):
                for b in range(n_bins):
                    rec[k][b].extend(v[b])
            elif k == "bias_ablation":
                for a, d in v.items():
                    for subk, subl in d.items():
                        rec[k][a][subk].extend(subl)
            else:
                for subk, subl in v.items():
                    rec[k][subk].extend(subl)
    meta["config"]["n_skies"] = len(rec["baseline_des_full"][0])
    meta["config"]["sky_start"] = 0
    meta["config"]["sky_end"] = meta["config"]["n_skies"]
    meta["config"]["total_wall_s"] = total_wall
    return finalize_closure_summary(meta, rec)


def plot_closure_figures(summary: dict) -> None:
    bins = summary["bins"]
    z_true = np.array([b["z_mean_true"] for b in bins])
    x = np.arange(len(bins))

    # Figure 1: Recovered vs true mean redshift per bin (12 skies)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))

    ax = axes[0]
    for b_idx in range(len(bins)):
        dzs = np.array(summary["baseline_des_full"][b_idx]["dz_per_sky"])
        jitter = np.linspace(-0.15, 0.15, len(dzs))
        ax.scatter(
            np.full_like(dzs, b_idx) + jitter,
            dzs,
            s=14, alpha=0.45, color="C0",
            label="Individual skies (1.5–5 cMpc)" if b_idx == 0 else None,
        )
    s_des = summary["baseline_des_full"]
    s_mod = summary["baseline_des_modes"]
    s_uni = summary["baseline_unions_full"]
    ax.errorbar(
        x - 0.14, [s["mean_dz"] for s in s_des], yerr=[s["se_mean_dz"] for s in s_des],
        fmt="o", ms=6, color="C0", capsize=3, label="Shift-stretch, 1.5–5 cMpc",
    )
    ax.errorbar(
        x, [s["mean_dz"] for s in s_mod], yerr=[s["se_mean_dz"] for s in s_mod],
        fmt="D", ms=5.5, color="C1", capsize=3, label="Mode amplitudes, 1.5–5 cMpc",
    )
    ax.errorbar(
        x + 0.14, [s["mean_dz"] for s in s_uni], yerr=[s["se_mean_dz"] for s in s_uni],
        fmt="s", ms=5.5, color="C2", capsize=3, label="Shift-stretch, 5–15 cMpc",
    )
    ax.axhline(0.0, color="0.4", ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Bin {i+1}\n($\\bar z={z_true[i]:.2f}$)" for i in range(len(bins))])
    ax.set_ylabel(r"$\langle z \rangle_{\rm rec} - \langle z \rangle_{\rm true}$")
    ax.set_title(f"12-sky closure (marginalised $b_u(z)$ + mag.)")
    ax.legend(frameon=False)

    ax = axes[1]
    w = 0.28
    ax.bar(x - w / 2, [s["mock_scatter"] for s in s_des], width=w, color="C0", label="Mock-to-mock std (1.5–5 cMpc)")
    ax.bar(x + w / 2, [s["mean_post_std"] for s in s_des], width=w, color="C1", label="Mean jackknife posterior std")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Bin {i+1}" for i in range(len(bins))])
    ax.set_ylabel(r"$\sigma(\langle z \rangle)$")
    ax.set_title(f"Error-bar calibration (12 skies, {summary['config']['n_patch']} patches)")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "wz_closure_bins.png", dpi=180)
    plt.close(fig)

    # Figure 2: 3-panel systematic ablations (bias evolution, magnification, scale/w_mm + DES Y6 band)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    # Panel 1: Bias evolution ablation on Bin 3
    ax = axes[0]
    alphas = [-0.5, 0.0, 1.0, 2.0]
    for mode_key, lbl, fmt, col in [
        ("bin3_fixed0", r"Fixed $\alpha=0$", "o-", "C0"),
        ("bin3_unions_a1", r"UNIONS prior $\alpha=1\pm 1$", "s-", "C1"),
        ("bin3_marg", r"Marginalised ($\alpha=0\pm 2.5$ + mag)", "D-", "C2"),
    ]:
        ys = [summary["bias_ablation"][str(a)][mode_key]["mean_dz"] for a in alphas]
        ye = [summary["bias_ablation"][str(a)][mode_key]["se_mean_dz"] for a in alphas]
        ax.errorbar(alphas, ys, yerr=ye, fmt=fmt, ms=5, capsize=3, color=col, label=lbl)
    ax.axhline(0.0, color="0.4", ls=":")
    ax.axhspan(-0.082, -0.035, color="0.85", alpha=0.5, label="DES Y6 offset range")
    ax.set_xlabel(r"True source bias slope $\alpha_{\rm true}$")
    ax.set_ylabel(r"$\langle z \rangle_{\rm rec} - \langle z \rangle_{\rm true}$ (Bin 3)")
    ax.set_title("Dependence on $b_u(z)$ evolution")
    ax.legend(frameon=False)

    # Panel 2: Magnification ablation across all 4 bins
    ax = axes[1]
    for key, lbl, fmt, col, dx in [
        ("nomag_mock_des_nomag_fit", "Mag OFF mock, mag OFF fit", "o-", "C0", -0.12),
        ("baseline_des_full", "Mag ON mock, mag marginalised", "D-", "C2", 0.0),
        ("baseline_des_nomag_fit", "Mag ON mock, mag ignored", "s-", "C1", +0.12),
    ]:
        ys = [s["mean_dz"] for s in summary[key]]
        ye = [s["se_mean_dz"] for s in summary[key]]
        ax.errorbar(x + dx, ys, yerr=ye, fmt=fmt, ms=5, capsize=3, color=col, label=lbl)
    ax.axhline(0.0, color="0.4", ls=":")
    ax.axhspan(-0.082, -0.035, color="0.85", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"B{i+1}\n($\\alpha_u={bins[i]['mag_alpha']}$)" for i in range(len(bins))])
    ax.set_ylabel(r"$\langle z \rangle_{\rm rec} - \langle z \rangle_{\rm true}$")
    ax.set_title("Dependence on magnification (1.5–5 cMpc)")
    ax.legend(frameon=False)

    # Panel 3: Scale cuts, w_mm(z), and UNIONS clustering-alone diagnosis
    ax = axes[2]
    for key, lbl, fmt, col, dx in [
        ("baseline_des_full", "Full marg., 1.5–5 cMpc", "o-", "C0", -0.15),
        ("baseline_unions_recipe", "UNIONS recipe, 5–15 cMpc", "s--", "C2", -0.05),
        ("baseline_des_unions_recipe", "UNIONS recipe, 1.5–5 cMpc", "s-", "C1", +0.05),
        ("baseline_des_linwmm", r"Linear $w_{mm}$, 1.5–5 cMpc", "^-", "C3", +0.12),
        ("baseline_des_nowmm", r"No $w_{mm}$ ($w_{ur}/\sqrt{w_{rr}}$), 1.5–5", "v-", "C4", +0.19),
    ]:
        ys = [s["mean_dz"] for s in summary[key]]
        ye = [s["se_mean_dz"] for s in summary[key]]
        ax.errorbar(x + dx, ys, yerr=ye, fmt=fmt, ms=4.5, capsize=2.5, color=col, label=lbl)
    ax.axhline(0.0, color="0.4", ls=":")
    ax.axhspan(-0.082, -0.035, color="0.85", alpha=0.5, label="DES Y6 low band")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Bin {i+1}" for i in range(len(bins))])
    ax.set_ylabel(r"$\langle z \rangle_{\rm rec} - \langle z \rangle_{\rm true}$")
    ax.set_title(r"Scale cuts & $w_{mm}(z)$ diagnosis")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "wz_systematics_ablations.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["yaw", "closure", "all"], default="all")
    parser.add_argument("--n-skies", type=int, default=12)
    parser.add_argument("--sky-start", type=int, default=0)
    parser.add_argument("--sky-end", type=int, default=None)
    parser.add_argument("--chunk-out", type=Path, default=None)
    parser.add_argument("--merge-chunks", type=Path, nargs="*", default=None)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    if args.merge_chunks:
        merge_closure_chunks(args.merge_chunks)
        return
    if args.part in ("yaw", "all"):
        run_yaw_comparison(num_threads=args.threads)
    if args.part in ("closure", "all"):
        run_closure_test(
            n_skies=args.n_skies,
            num_threads=args.threads,
            sky_start=args.sky_start,
            sky_end=args.sky_end,
            chunk_out=args.chunk_out,
        )


if __name__ == "__main__":
    main()
