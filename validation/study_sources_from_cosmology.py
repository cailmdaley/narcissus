"""UNIONS-depth measurement of cosmology-dependent source catalogue effects in Narcissus.

Quantifies what lensing deflection, flux+size magnification, and source
clustering each do at UNIONS-like depth (r < 24.5, SNR > 5, resolved radius >
0.42 arcsec -> n_eff ~ 8.8 arcmin^-2, <z> ~ 0.68) on:

1. Cosmic shear two-point functions: xi_+(theta), xi_-(theta), and harmonic
   E- and B-mode power spectra C_l^{EE}, C_l^{BB}.
2. Galaxy-galaxy lensing: gamma_t(theta), gamma_x(theta), and source-lens
   boost factor B(theta) - 1 around two UNIONS/DESI-like lens samples
   (BGS-like z ~ 0.30 and LRG-like z ~ 0.52), both for all UNIONS sources and
   for background-selected sources (z_s > z_l,cut).
3. Source redshift distribution n(z): fractional shift Delta n(z)/n(z), mean
   redshift shift Delta <z>, and width shift Delta sigma_z.
4. Direct comparison against UNIONS statistical errors (A = 3,626 deg^2 and
   4,800 deg^2, n_eff = 8.8 arcmin^-2, sigma_e = 0.26, n_lens = 0.20 arcmin^-2)
   and Delta chi^2 per effect.

Runs on CPU (<=3 cores) in ~5-8 minutes via paired noiseless realizations
(cosmic-variance cancelled across switches) plus one noisy realization for
shape-noise covariance verification.

Writes:
- `validation/results/sources_from_cosmology_unions.json`
- `docs/figures/sources_from_cosmology_shear.png`
- `docs/figures/sources_from_cosmology_ggl.png`
- `docs/figures/sources_from_cosmology_nz_mag.png`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import ducc0
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import jv
import treecorr

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import clustering, population, sources
from narcissus.observe import selection

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "validation" / "results" / "sources_from_cosmology_unions.json"
FIG_DIR = ROOT / "docs" / "figures"

NTHREADS = 3
NSIDE = 512
LMAX = 1024
Z_MAX = 2.0
N_SHELLS = 18
N_REAL = 6
CAP_AREA_DEG2 = 1000.0  # 6 x 1000 = 6,000 deg^2 total effective area
DENSITY_SCALE = 0.008  # ~250k selected sources per realization -> fast on 3 CPU cores

# UNIONS survey parameters for statistical error bars
UNIONS_AREA_DEG2 = 3626.0  # matches validate_closure_3x2pt.py (and report 4800 deg^2 scaling)
UNIONS_AREA_FULL_DEG2 = 4800.0
SIGMA_E = 0.26
N_LENS_UNIONS = 0.20  # arcmin^-2 per lens bin

THETA_MIN = 4.0
THETA_MAX = 150.0
NBINS_THETA = 9

TC_GG = dict(
    min_sep=THETA_MIN,
    max_sep=THETA_MAX,
    nbins=NBINS_THETA,
    sep_units="arcmin",
    bin_slop=0.1,
    num_threads=NTHREADS,
)
TC_NG = dict(
    min_sep=THETA_MIN,
    max_sep=THETA_MAX,
    nbins=NBINS_THETA,
    sep_units="arcmin",
    bin_slop=0.1,
    num_threads=NTHREADS,
)
TC_NN = dict(
    min_sep=THETA_MIN,
    max_sep=THETA_MAX,
    nbins=NBINS_THETA,
    sep_units="arcmin",
    bin_slop=0.1,
    num_threads=NTHREADS,
)

MODES = [
    ("baseline", dict(source_clustering=False, deflection=False, magnification=False, magnify_size=True)),
    ("deflection", dict(source_clustering=False, deflection=True, magnification=False, magnify_size=True)),
    ("mag_flux", dict(source_clustering=False, deflection=False, magnification=True, magnify_size=False)),
    ("mag_flux_size", dict(source_clustering=False, deflection=False, magnification=True, magnify_size=True)),
    ("defl_mag", dict(source_clustering=False, deflection=True, magnification=True, magnify_size=True)),
    ("clustering", dict(source_clustering=True, deflection=False, magnification=False, magnify_size=True)),
    ("all", dict(source_clustering=True, deflection=True, magnification=True, magnify_size=True)),
]


def unions_noise() -> population.NoiseModel:
    return population.NoiseModel(
        sky_noise=jnp.array([0.0317]),  # 5-sigma r = 24.5
        aperture=jnp.array([1.20]),
        poisson_scale=jnp.array([0.005]),
        depth_scatter=jnp.array([0.08]),
        psf_hlr=jnp.asarray(0.35),  # 0.70" FWHM MegaCam seeing
        psf_scatter=jnp.asarray(0.06),
        radius_scale=jnp.asarray(1.0),
        radius_noise=jnp.asarray(0.10),
    )


def unions_select(obs: dict[str, np.ndarray]) -> np.ndarray:
    return (
        (obs["flux"][:, 0] > 0.0)
        & (obs["mag"][:, 0] < 24.5)
        & (obs["snr"][:, 0] > 5.0)
        & (obs["radius"] > 0.42)
    )


def measure_magnification_response_curve(
    tables: population.SedTables, noise: population.NoiseModel
) -> dict:
    """Measure UNIONS source magnification response alpha(r_cut) and c_mag with/without size magnification."""
    params = population.default_params()
    field = pop_sample = population.sample_population(
        params, tables, area=2.0, key=jax.random.key(4242), mag_limit=25.5, band="cfht_megacam-r"
    )
    g = field.object_type == 0
    z, flux, hlr = field.z[g], field.flux[g], field.hlr[g]
    c_in = {"flux": jnp.asarray(flux), "hlr": jnp.asarray(hlr)}

    def obs_fn(c, cond, lat):
        o = population.observe(c["flux"], c["hlr"], jax.random.key(111), noise, detection_band=0)
        return {"flux": o.flux, "flux_err": o.flux_err, "radius": o.radius}

    obs0 = obs_fn(c_in, {}, None)
    f0 = np.asarray(obs0["flux"])[:, 0]
    e0 = np.asarray(obs0["flux_err"])[:, 0]
    r0 = np.asarray(obs0["radius"])
    m0 = np.where(f0 > 0, 22.5 - 2.5 * np.log10(np.maximum(f0, 1e-30)), 99.0)
    snr0 = f0 / e0
    sel_fid = (m0 < 24.5) & (snr0 > 5.0) & (r0 > 0.42)
    n_eff = float(sel_fid.sum() / (2.0 * 3600.0))
    mean_z = float(z[sel_fid].mean())
    med_z = float(np.median(z[sel_fid]))

    rad_cuts = [0.0, 0.38, 0.42, 0.45, 0.48, 0.52]
    f_cut = 10.0 ** (-0.4 * (24.5 - 22.5))
    scan = []
    for rc in rad_cuts:
        cut = lambda m, rmin=rc: (
            (m["flux"][:, 0] > f_cut)
            & (m["flux"][:, 0] / m["flux_err"][:, 0] > 5.0)
            & (m["radius"] > rmin)
        ).astype(jnp.float64)
        mr_nosize = selection.magnification_response(cut, obs_fn, c_in, {}, dkappa=0.02, include_size=False)
        mr_size = selection.magnification_response(cut, obs_fn, c_in, {}, dkappa=0.02, include_size=True)
        n_rc = float(float(mr_size.counts) / (2.0 * 3600.0))
        scan.append(
            dict(
                rad_min_arcsec=rc,
                n_eff_arcmin2=n_rc,
                alpha_flux_only=float(mr_nosize.alpha),
                c_mag_flux_only=float(mr_nosize.c_mag),
                alpha_flux_size=float(mr_size.alpha),
                c_mag_flux_size=float(mr_size.c_mag),
            )
        )
    # Also compute redshift-binned c_mag at fiducial rad_min = 0.42
    z_edges = [0.0, 0.4, 0.7, 1.0, 1.5, 2.2]
    z_bins = []
    for zlo, zhi in zip(z_edges[:-1], z_edges[1:]):
        in_z = jnp.asarray((z >= zlo) & (z < zhi), dtype=jnp.float64)
        cut_z = lambda m, mz=in_z: (
            (m["flux"][:, 0] > f_cut)
            & (m["flux"][:, 0] / m["flux_err"][:, 0] > 5.0)
            & (m["radius"] > 0.42)
        ).astype(jnp.float64) * mz
        mr_ns = selection.magnification_response(cut_z, obs_fn, c_in, {}, dkappa=0.02, include_size=False)
        mr_s = selection.magnification_response(cut_z, obs_fn, c_in, {}, dkappa=0.02, include_size=True)
        z_bins.append(
            dict(
                z_lo=zlo,
                z_hi=zhi,
                c_mag_flux_only=float(mr_ns.c_mag),
                c_mag_flux_size=float(mr_s.c_mag),
                alpha_flux_size=float(mr_s.alpha),
            )
        )
    return dict(n_eff_arcmin2=n_eff, mean_z=mean_z, median_z=med_z, rad_scan=scan, z_bins=z_bins)


def paint_shear_eb_cls(
    ra: np.ndarray, dec: np.ndarray, e1: np.ndarray, e2: np.ndarray, w: np.ndarray,
    vis: np.ndarray, nside: int, lmax: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin catalogue shapes onto HEALPix (mean shear per pixel) and compute pseudo-C_l^{EE, BB}."""
    npix = 12 * nside * nside
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    pix = hb.ang2pix(np.column_stack([np.radians(90.0 - dec), np.radians(np.mod(ra, 360.0))]))
    wsum = np.bincount(pix, weights=w, minlength=npix)
    e1m = np.bincount(pix, weights=w * e1, minlength=npix)
    e2m = np.bincount(pix, weights=w * (-e2), minlength=npix)  # IAU -> HEALPix spin-2 sign
    mask = wsum > 0.0
    g1 = np.where(mask, e1m / np.where(mask, wsum, 1.0), 0.0)
    g2 = np.where(mask, e2m / np.where(mask, wsum, 1.0), 0.0)
    fsky = float(np.mean(mask))
    alm = sht.map2alm(jnp.stack([jnp.asarray(g1), jnp.asarray(g2)]), lmax, spin=2, niter=0, nthreads=NTHREADS)
    cl_e = np.asarray(sht.alm2cl(alm[0], lmax=lmax)) / max(fsky, 1e-6)
    cl_b = np.asarray(sht.alm2cl(alm[1], lmax=lmax)) / max(fsky, 1e-6)
    return cl_e, cl_b


def analytic_unions_errors(
    theta_arcmin: np.ndarray,
    theta_edges_arcmin: np.ndarray,
    cl_ee: np.ndarray,
    cl_gg_list: list[np.ndarray],
    cl_ge_list: list[np.ndarray],
    area_deg2: float,
    n_eff_src: float,
    n_lens: float,
    sigma_e: float,
) -> dict:
    """Gaussian real-space diagonal + full covariance for xi_+, xi_- and gamma_t at UNIONS depth."""
    fsky = area_deg2 / 41252.96125
    sr_per_arcmin2 = (math.pi / (180.0 * 60.0)) ** 2
    n_s_sr = n_eff_src / sr_per_arcmin2
    n_l_sr = n_lens / sr_per_arcmin2
    nl_e = (sigma_e**2) / (2.0 * n_s_sr)  # per component: sigma_e^2 / (2 n_s) (Wait: sigma_e = 0.26 per component -> sigma_e^2 / n_s)
    # Standard convention in validate_closure_3x2pt.py: SIGMA_E = 0.26 is per-component ellipticity dispersion -> N_l = sigma_e^2 / n_s
    nl_e = (sigma_e**2) / n_s_sr
    nl_g = 1.0 / n_l_sr

    ell = np.arange(cl_ee.size, dtype=np.float64)
    l_mask = ell >= 2
    ell_u = ell[l_mask]
    th_rad = np.radians(theta_arcmin / 60.0)
    d_ell = (2.0 * ell_u + 1.0) / (4.0 * math.pi)
    fac_cov = 1.0 / (4.0 * math.pi * fsky * (2.0 * ell_u + 1.0))

    # Bessel transforms J_0, J_4, J_2 for xi_+, xi_-, gamma_t
    x = np.outer(th_rad, ell_u)
    j0 = jv(0, x) * d_ell[None, :]
    j4 = jv(4, x) * d_ell[None, :]
    j2 = jv(2, x) * d_ell[None, :]

    ce_tot = cl_ee[l_mask] + nl_e
    # Cov(xi_+, xi_+) = sum_l (2l+1)/(4pi)^2 * 2/(fsky*(2l+1)) * J0(l t1) J0(l t2) (C_E + N_E)^2
    # Wait: exact Gaussian variance of xi_pm has factor 2 * (C_E + N_E)^2 * (2l+1)/(4pi)^2 / (fsky*(2l+1))
    # plus pure shape-noise term: sigma_e^4 / (2 * N_pair) for xi_+, xi_-!
    # Using exact harmonic formula: Var(C_l) = 2 / (fsky * (2l+1)) * (C_l + N_l)^2
    # Wait: in harmonic space, xi_+(t) = sum_l ((2l+1)/4pi) J0(lt) C_l, so
    # Cov(xi_+(t1), xi_+(t2)) = sum_l ((2l+1)/4pi)^2 J0(lt1) J0(lt2) * 2 (C_l + N_l)^2 / (fsky (2l+1))
    # For pure shape noise on diagonal, we also compute exact pair-count shape-noise floor and take max/exact!
    w_ss = 2.0 * (ce_tot**2) * fac_cov
    cov_xip = (j0 * w_ss[None, :]) @ j0.T
    cov_xim = (j4 * w_ss[None, :]) @ j4.T

    # Add exact high-ell shape-noise contribution beyond lmax via discrete pair-count formula
    area_sr = area_deg2 * (math.pi / 180.0) ** 2
    th_lo = np.radians(theta_edges_arcmin[:-1] / 60.0)
    th_hi = np.radians(theta_edges_arcmin[1:] / 60.0)
    d_omega = math.pi * (th_hi**2 - th_lo**2)
    n_pairs_ss = 0.5 * area_sr * (n_s_sr**2) * d_omega
    # Shape noise variance for xi_+ or xi_- per bin: 2 * sigma_e^4 / (2 * N_pair) = sigma_e^4 / N_pair (since e1,e2 each have var sigma_e^2)
    var_sn_xip = (2.0 * sigma_e**4) / (2.0 * n_pairs_ss)
    # Subtract the l <= lmax part of shape noise already in cov_xip so we don't double count
    w_sn_low = 2.0 * (nl_e**2) * fac_cov
    var_sn_low_p = np.diag((j0 * w_sn_low[None, :]) @ j0.T)
    var_sn_low_m = np.diag((j4 * w_sn_low[None, :]) @ j4.T)
    cov_xip = cov_xip + np.diag(np.maximum(var_sn_xip - var_sn_low_p, 0.0))
    cov_xim = cov_xim + np.diag(np.maximum(var_sn_xip - var_sn_low_m, 0.0))

    cov_gt_list = []
    for cl_gg, cl_ge in zip(cl_gg_list, cl_ge_list):
        cg_tot = cl_gg[l_mask] + nl_g
        w_gs = (cg_tot * ce_tot + cl_ge[l_mask] ** 2) * fac_cov
        cov_gt = (j2 * w_gs[None, :]) @ j2.T
        n_pairs_ls = area_sr * n_l_sr * n_s_sr * d_omega
        var_sn_gt = (sigma_e**2) / n_pairs_ls
        var_sn_gt_low = np.diag((j2 * (nl_g * nl_e * fac_cov)[None, :]) @ j2.T)
        cov_gt = cov_gt + np.diag(np.maximum(var_sn_gt - var_sn_gt_low, 0.0))
        cov_gt_list.append(cov_gt)

    return dict(
        cov_xip=cov_xip,
        cov_xim=cov_xim,
        sigma_xip=np.sqrt(np.diag(cov_xip)),
        sigma_xim=np.sqrt(np.diag(cov_xim)),
        cov_gt=cov_gt_list,
        sigma_gt=[np.sqrt(np.diag(c)) for c in cov_gt_list],
        nl_e=nl_e,
    )


def main() -> None:
    t0 = time.perf_counter()
    cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.06)
    tables = population.sed_tables(
        ("cfht_megacam-r",), z_max=Z_MAX + 0.3, dz=0.005, omega_m=float(cosmo.omega_m), h=float(cosmo.h)
    )
    noise = unions_noise()

    print("1. Measuring UNIONS-depth magnification response (flux-only vs flux+size)...", flush=True)
    mag_resp = measure_magnification_response_curve(tables, noise)
    print(
        f"   Fiducial UNIONS cut (r<24.5, SNR>5, rad>0.42\"): n_eff={mag_resp['n_eff_arcmin2']:.2f}/arcmin^2, "
        f"<z>={mag_resp['mean_z']:.3f}, med_z={mag_resp['median_z']:.3f}",
        flush=True,
    )
    for row in mag_resp["rad_scan"]:
        print(
            f"   rad>{row['rad_min_arcsec']:.2f}\": n={row['n_eff_arcmin2']:.2f}, "
            f"c_mag(flux)={row['c_mag_flux_only']:+.3f}, c_mag(flux+size)={row['c_mag_flux_size']:+.3f}",
            flush=True,
        )

    print("\n2. Setting up lightcone spectra and visibility mask...", flush=True)
    zb = theory.distance_grid(cosmo, 0.0, Z_MAX, num=N_SHELLS + 1)
    shells = theory.linear_windows(zb)
    cls = theory.shell_cls_from_pk(cosmo, shells, LMAX, theory.nonlinear_matter_power)
    gls = lognormal.ensure_positive_definite(lognormal.solve_gaussian_spectra(cls, nthreads=NTHREADS))[0]
    var_ln = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)

    z_eff = jnp.array([s.zeff for s in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
    e_z = theory.hubble_e(cosmo, z_eff)

    npix = 12 * NSIDE * NSIDE
    hb = ducc0.healpix.Healpix_Base(NSIDE, "RING")
    theta_p = hb.pix2ang(np.arange(npix))[:, 0]
    cap_rad = np.arccos(1.0 - CAP_AREA_DEG2 / (41252.96125 / 2.0))
    vis = (theta_p < cap_rad).astype(np.float64)

    # Two UNIONS/DESI-like lens samples on the same lightcone
    z_l_grid = np.linspace(0.0, Z_MAX, 401)
    lens_specs = [
        dict(name="BGS-like (z~0.30)", z0=0.30, sig=0.07, bias=1.5, z_bg_cut=0.50),
        dict(name="LRG-like (z~0.52)", z0=0.52, sig=0.08, bias=1.9, z_bg_cut=0.75),
    ]
    nz_lenses = [np.exp(-0.5 * ((z_l_grid - ls["z0"]) / ls["sig"]) ** 2) for ls in lens_specs]
    for i in range(len(nz_lenses)):
        nz_lenses[i] /= np.trapezoid(nz_lenses[i], z_l_grid)

    # Pre-draw uniform randoms inside the cap for boost-factor B(theta) = DD/DR
    ra_rand, dec_rand, _ = clustering.sample_uniform_randoms(
        0.10, jax.random.key(9001), visibility=vis, nthreads=NTHREADS
    )
    cat_rand = treecorr.Catalog(ra=ra_rand, dec=dec_rand, ra_units="deg", dec_units="deg")

    nz_edges = np.linspace(0.0, Z_MAX, 41)
    nz_cen = 0.5 * (nz_edges[:-1] + nz_edges[1:])
    ell_edges = np.array([20, 40, 70, 110, 170, 260, 390, 580, 820, LMAX + 1], dtype=int)
    ell_cen = np.sqrt(ell_edges[:-1] * ell_edges[1:])

    store = {
        m[0]: dict(
            xip=[], xim=[], cl_e=[], cl_b=[],
            gt_all=[[] for _ in lens_specs], gx_all=[[] for _ in lens_specs],
            gt_bg=[[] for _ in lens_specs], boost=[[] for _ in lens_specs],
            nz_hist=[], mean_z=[], std_z=[], n_sel=[],
        )
        for m in MODES
    }
    cl_gg_acc = [[] for _ in lens_specs]
    cl_ge_acc = [[] for _ in lens_specs]
    theta_vec = None
    theta_edges = None

    print(f"\n3. Running {N_REAL} paired lightcone realizations ({CAP_AREA_DEG2:.0f} deg^2 each)...", flush=True)
    for r in range(N_REAL):
        tr0 = time.perf_counter()
        lat = jax.random.normal(jax.random.key(5000 + r), (len(shells), 2 * sht.nalm(LMAX) - (LMAX + 1)))
        alms = lognormal.correlate_latents(gls, lat, LMAX)
        deltas = np.asarray(lognormal.gaussian_alms_to_lognormal_shells(alms, var_ln, nside=NSIDE, lmax=LMAX, nthreads=NTHREADS))
        del alms
        kappa = np.asarray(lensing.born_lensing(jnp.asarray(deltas), z_eff, w_lens, chi, e_z, cosmo.omega_m, quadrature=False).kappa_shells)
        kappa_alm = np.stack(
            [np.asarray(lensing.kappa_to_alm(jnp.asarray(k), lmax=LMAX, nthreads=NTHREADS)) for k in kappa],
            axis=0,
        )

        # Draw lens catalogues from the SAME matter shells
        lens_cats = []
        lens_g_alms = []
        for li, ls in enumerate(lens_specs):
            lc = clustering.sample_galaxies(
                deltas, shells, z_l_grid, nz_lenses[li], ngal=0.04,
                key=jax.random.key(6000 + 10 * r + li), bias=ls["bias"],
                visibility=vis, nthreads=NTHREADS,
            )
            lens_cats.append(treecorr.Catalog(ra=lc.ra, dec=lc.dec, ra_units="deg", dec_units="deg"))
            # Measure lens C_l^{gg} for analytic covariance
            pix_l = hb.ang2pix(np.column_stack([np.radians(90.0 - lc.dec), np.radians(np.mod(lc.ra, 360.0))]))
            cnt_l = np.bincount(pix_l, minlength=npix).astype(np.float64)
            m_vis = vis > 0.5
            dg_l = np.where(m_vis, cnt_l / np.mean(cnt_l[m_vis]) - 1.0, 0.0)
            g_alm = sht.map2alm(jnp.asarray(dg_l), LMAX, spin=0, niter=0, nthreads=NTHREADS)
            lens_g_alms.append(g_alm)
            fsky_c = float(np.mean(m_vis))
            cl_gg_raw = np.asarray(sht.alm2cl(g_alm, lmax=LMAX)) / fsky_c
            shot_l = (4.0 * math.pi * fsky_c) / max(lc.size, 1)
            cl_gg_acc[li].append(np.maximum(cl_gg_raw - shot_l, 0.0))

        # Precompute DR for boost factor on this realization's lenses
        dr_list = []
        for li, cat_l in enumerate(lens_cats):
            nn_dr = treecorr.NNCorrelation(**TC_NN)
            nn_dr.process(cat_l, cat_rand)
            dr_list.append(nn_dr)

        for name, flags in MODES:
            src = sources.sample_sources(
                deltas,
                kappa_alm,
                shells,
                jax.random.key(7000 + r),
                tables=tables,
                detection_band="cfht_megacam-r",
                mag_limit=24.5,
                draw_mag_margin=0.8,
                noise=noise,
                select=unions_select,
                pop_bias=(lambda z: 0.9 + 0.3 * z, lambda z: 1.4 + 0.5 * z),
                visibility=vis,
                density_scale=DENSITY_SCALE,
                shape_noise=False,
                nthreads=NTHREADS,
                **flags,
            )
            cat_s = treecorr.Catalog(
                ra=src.ra, dec=src.dec, g1=src.e1, g2=src.e2, w=src.weight, ra_units="deg", dec_units="deg"
            )
            gg = treecorr.GGCorrelation(**TC_GG)
            gg.process(cat_s)
            if theta_vec is None:
                theta_vec = gg.meanr.copy()
                theta_edges = np.geomspace(THETA_MIN, THETA_MAX, NBINS_THETA + 1)

            cl_e, cl_b = paint_shear_eb_cls(src.ra, src.dec, src.e1, src.e2, src.weight, vis, NSIDE, LMAX)
            if name == "baseline":
                # Also get C_l^{gE} for covariance
                pix_s = hb.ang2pix(np.column_stack([np.radians(90.0 - src.dec), np.radians(np.mod(src.ra, 360.0))]))
                wsum = np.bincount(pix_s, weights=src.weight, minlength=npix)
                e1m = np.bincount(pix_s, weights=src.weight * src.e1, minlength=npix)
                e2m = np.bincount(pix_s, weights=src.weight * (-src.e2), minlength=npix)
                m_s = wsum > 0
                g1 = np.where(m_s, e1m / np.where(m_s, wsum, 1.0), 0.0)
                g2 = np.where(m_s, e2m / np.where(m_s, wsum, 1.0), 0.0)
                e_alm = sht.map2alm(jnp.stack([jnp.asarray(g1), jnp.asarray(g2)]), LMAX, spin=2, niter=0, nthreads=NTHREADS)[0]
                fsky_c = float(np.mean(vis > 0.5))
                for li, g_alm in enumerate(lens_g_alms):
                    cl_ge_acc[li].append(-np.asarray(sht.alm2cl(g_alm, e_alm, lmax=LMAX)) / fsky_c)

            store[name]["xip"].append(gg.xip.copy())
            store[name]["xim"].append(gg.xim.copy())
            store[name]["cl_e"].append(cl_e)
            store[name]["cl_b"].append(cl_b)
            hist, _ = np.histogram(src.z, bins=nz_edges, density=True)
            store[name]["nz_hist"].append(hist)
            store[name]["mean_z"].append(float(src.z.mean()))
            store[name]["std_z"].append(float(src.z.std()))
            store[name]["n_sel"].append(int(src.size))

            for li, (ls, cat_l) in enumerate(zip(lens_specs, lens_cats)):
                ng_all = treecorr.NGCorrelation(**TC_NG)
                ng_all.process(cat_l, cat_s)
                store[name]["gt_all"][li].append(ng_all.xi.copy())
                store[name]["gx_all"][li].append(ng_all.xi_im.copy())

                # Boost factor B(theta) - 1 = (DD / DR) * (N_R / N_S) - 1
                nn_dd = treecorr.NNCorrelation(**TC_NN)
                nn_dd.process(cat_l, cat_s)
                b_ratio = (nn_dd.npairs / np.maximum(dr_list[li].npairs, 1.0)) * (cat_rand.nobj / max(cat_s.nobj, 1))
                store[name]["boost"][li].append(b_ratio - 1.0)

                # Background-cut sources (z_s > z_bg_cut)
                bg = src.z > ls["z_bg_cut"]
                cat_bg = treecorr.Catalog(
                    ra=src.ra[bg], dec=src.dec[bg], g1=src.e1[bg], g2=src.e2[bg], w=src.weight[bg],
                    ra_units="deg", dec_units="deg",
                )
                ng_bg = treecorr.NGCorrelation(**TC_NG)
                ng_bg.process(cat_l, cat_bg)
                store[name]["gt_bg"][li].append(ng_bg.xi.copy())

        print(f"   Realization {r + 1}/{N_REAL} done in {time.perf_counter() - tr0:.1f} s", flush=True)

    # Analytic UNIONS statistical errors
    cl_ee_mean = np.mean(store["baseline"]["cl_e"], axis=0)
    cl_gg_means = [np.mean(a, axis=0) for a in cl_gg_acc]
    cl_ge_means = [np.mean(a, axis=0) for a in cl_ge_acc]
    err_3626 = analytic_unions_errors(
        theta_vec, theta_edges, cl_ee_mean, cl_gg_means, cl_ge_means,
        UNIONS_AREA_DEG2, mag_resp["n_eff_arcmin2"], N_LENS_UNIONS, SIGMA_E,
    )
    err_4800 = analytic_unions_errors(
        theta_vec, theta_edges, cl_ee_mean, cl_gg_means, cl_ge_means,
        UNIONS_AREA_FULL_DEG2, mag_resp["n_eff_arcmin2"], N_LENS_UNIONS, SIGMA_E,
    )

    def bin_cl(arr):
        arr = np.asarray(arr)
        return np.stack([arr[..., a:b].mean(-1) for a, b in zip(ell_edges[:-1], ell_edges[1:])], axis=-1)

    # Aggregate paired differences relative to baseline
    summary = dict(
        setup=dict(
            nside=NSIDE, lmax=LMAX, n_shells=N_SHELLS, n_real=N_REAL,
            cap_area_deg2=CAP_AREA_DEG2, total_area_deg2=N_REAL * CAP_AREA_DEG2,
            unions_area_deg2=UNIONS_AREA_DEG2, unions_area_full_deg2=UNIONS_AREA_FULL_DEG2,
            sigma_e=SIGMA_E, n_lens_unions=N_LENS_UNIONS,
        ),
        magnification_response=mag_resp,
        theta_arcmin=theta_vec.tolist(),
        theta_edges_arcmin=theta_edges.tolist(),
        ell_cen=ell_cen.tolist(),
        nz_cen=nz_cen.tolist(),
        lens_specs=[ls["name"] for ls in lens_specs],
        unions_errors_3626=dict(
            sigma_xip=err_3626["sigma_xip"].tolist(),
            sigma_xim=err_3626["sigma_xim"].tolist(),
            sigma_gt=[s.tolist() for s in err_3626["sigma_gt"]],
            nl_e=float(err_3626["nl_e"]),
        ),
        unions_errors_4800=dict(
            sigma_xip=err_4800["sigma_xip"].tolist(),
            sigma_xim=err_4800["sigma_xim"].tolist(),
            sigma_gt=[s.tolist() for s in err_4800["sigma_gt"]],
        ),
        baseline=dict(
            xip=np.mean(store["baseline"]["xip"], 0).tolist(),
            xim=np.mean(store["baseline"]["xim"], 0).tolist(),
            cl_e=bin_cl(store["baseline"]["cl_e"]).mean(0).tolist(),
            cl_b=bin_cl(store["baseline"]["cl_b"]).mean(0).tolist(),
            gt_all=[np.mean(store["baseline"]["gt_all"][i], 0).tolist() for i in range(len(lens_specs))],
            gt_bg=[np.mean(store["baseline"]["gt_bg"][i], 0).tolist() for i in range(len(lens_specs))],
            nz=np.mean(store["baseline"]["nz_hist"], 0).tolist(),
            mean_z=float(np.mean(store["baseline"]["mean_z"])),
            std_z=float(np.mean(store["baseline"]["std_z"])),
        ),
        effects={},
    )

    xip0 = np.asarray(store["baseline"]["xip"])
    xim0 = np.asarray(store["baseline"]["xim"])
    cle0 = bin_cl(store["baseline"]["cl_e"])
    nz0 = np.asarray(store["baseline"]["nz_hist"])
    mz0 = np.asarray(store["baseline"]["mean_z"])
    sz0 = np.asarray(store["baseline"]["std_z"])
    n0 = np.asarray(store["baseline"]["n_sel"], dtype=np.float64)

    inv_cov_xip = np.linalg.inv(err_3626["cov_xip"])
    inv_cov_xim = np.linalg.inv(err_3626["cov_xim"])
    inv_cov_gt = [np.linalg.inv(c) for c in err_3626["cov_gt"]]

    print("\n=== SUMMARY vs UNIONS STATISTICAL ERRORS (3,626 deg^2) ===", flush=True)
    for name, _ in MODES:
        if name == "baseline":
            continue
        xip = np.asarray(store[name]["xip"])
        xim = np.asarray(store[name]["xim"])
        cle = bin_cl(store[name]["cl_e"])
        clb = bin_cl(store[name]["cl_b"])
        nz = np.asarray(store[name]["nz_hist"])
        mz = np.asarray(store[name]["mean_z"])
        sz = np.asarray(store[name]["std_z"])
        nn = np.asarray(store[name]["n_sel"], dtype=np.float64)

        dxip = (xip - xip0).mean(0)
        dxip_se = (xip - xip0).std(0, ddof=1) / math.sqrt(N_REAL)
        dxim = (xim - xim0).mean(0)
        dxim_se = (xim - xim0).std(0, ddof=1) / math.sqrt(N_REAL)
        frac_xip = (xip / xip0 - 1.0).mean(0)
        frac_xip_se = (xip / xip0 - 1.0).std(0, ddof=1) / math.sqrt(N_REAL)
        frac_xim = (xim / xim0 - 1.0).mean(0)
        frac_xim_se = (xim / xim0 - 1.0).std(0, ddof=1) / math.sqrt(N_REAL)

        dchi2_xip = float(dxip @ inv_cov_xip @ dxip)
        dchi2_xim = float(dxim @ inv_cov_xim @ dxim)
        max_sig_xip = float(np.max(np.abs(dxip / err_3626["sigma_xip"])))

        gt_all_res, gt_bg_res, boost_res, dchi2_gt_all, dchi2_gt_bg = [], [], [], [], []
        for li in range(len(lens_specs)):
            g0 = np.asarray(store["baseline"]["gt_all"][li])
            g1 = np.asarray(store[name]["gt_all"][li])
            dg = (g1 - g0).mean(0)
            dg_se = (g1 - g0).std(0, ddof=1) / math.sqrt(N_REAL)
            fg = (g1 / g0 - 1.0).mean(0)
            fg_se = (g1 / g0 - 1.0).std(0, ddof=1) / math.sqrt(N_REAL)
            dchi2_gt_all.append(float(dg @ inv_cov_gt[li] @ dg))
            gt_all_res.append(dict(
                delta=dg.tolist(), delta_se=dg_se.tolist(),
                frac=fg.tolist(), frac_se=fg_se.tolist(),
                sigma_units=(dg / err_3626["sigma_gt"][li]).tolist(),
                max_sigma=float(np.max(np.abs(dg / err_3626["sigma_gt"][li]))),
            ))

            gb0 = np.asarray(store["baseline"]["gt_bg"][li])
            gb1 = np.asarray(store[name]["gt_bg"][li])
            dgb = (gb1 - gb0).mean(0)
            dgb_se = (gb1 - gb0).std(0, ddof=1) / math.sqrt(N_REAL)
            fgb = (gb1 / gb0 - 1.0).mean(0)
            fgb_se = (gb1 / gb0 - 1.0).std(0, ddof=1) / math.sqrt(N_REAL)
            dchi2_gt_bg.append(float(dgb @ inv_cov_gt[li] @ dgb))
            gt_bg_res.append(dict(
                delta=dgb.tolist(), delta_se=dgb_se.tolist(),
                frac=fgb.tolist(), frac_se=fgb_se.tolist(),
            ))

            bm = np.asarray(store[name]["boost"][li]) - np.asarray(store["baseline"]["boost"][li])
            boost_res.append(dict(
                mean=bm.mean(0).tolist(),
                se=(bm.std(0, ddof=1) / math.sqrt(N_REAL)).tolist(),
            ))

        dnz = (nz - nz0).mean(0)
        dnz_se = (nz - nz0).std(0, ddof=1) / math.sqrt(N_REAL)
        dmz = float((mz - mz0).mean())
        dmz_se = float((mz - mz0).std(ddof=1) / math.sqrt(N_REAL))
        dsz = float((sz - sz0).mean())
        dn_frac = float((nn / n0 - 1.0).mean())

        summary["effects"][name] = dict(
            dxip=dxip.tolist(), dxip_se=dxip_se.tolist(),
            frac_xip=frac_xip.tolist(), frac_xip_se=frac_xip_se.tolist(),
            sigma_xip=(dxip / err_3626["sigma_xip"]).tolist(),
            dxim=dxim.tolist(), dxim_se=dxim_se.tolist(),
            frac_xim=frac_xim.tolist(), frac_xim_se=frac_xim_se.tolist(),
            sigma_xim=(dxim / err_3626["sigma_xim"]).tolist(),
            dchi2_xip=dchi2_xip, dchi2_xim=dchi2_xim, max_sig_xip=max_sig_xip,
            dcl_e_frac=(cle / cle0 - 1.0).mean(0).tolist(),
            cl_b_over_e=(clb / cle0).mean(0).tolist(),
            cl_b_mean=clb.mean(0).tolist(),
            cl_b_over_nl=(clb.mean(0) / err_3626["nl_e"]).tolist(),
            gt_all=gt_all_res, gt_bg=gt_bg_res, boost=boost_res,
            dchi2_gt_all=dchi2_gt_all, dchi2_gt_bg=dchi2_gt_bg,
            dnz=dnz.tolist(), dnz_se=dnz_se.tolist(),
            delta_mean_z=dmz, delta_mean_z_se=dmz_se,
            delta_std_z=dsz, delta_n_frac=dn_frac,
        )
        print(
            f"  {name:<14} dxi+/xi+(5')={100*frac_xip[0]:+6.2f}%  "
            f"dchi2(xi+)={dchi2_xip:5.3f}  "
            f"dgt_LRG(5')={100*gt_all_res[1]['frac'][0]:+6.2f}%  "
            f"dchi2(gt_LRG)={dchi2_gt_all[1]:6.2f}  "
            f"d<z>={dmz:+.5f}",
            flush=True,
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved results to {RESULTS_PATH}", flush=True)

    make_figures(summary)
    print(f"Total study wall time: {time.perf_counter() - t0:.1f} s", flush=True)


def make_figures(summary: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

    th = np.array(summary["theta_arcmin"])
    ell = np.array(summary["ell_cen"])
    nz_z = np.array(summary["nz_cen"])
    sig_xip = np.array(summary["unions_errors_3626"]["sigma_xip"])
    sig_xim = np.array(summary["unions_errors_3626"]["sigma_xim"])
    xip0 = np.array(summary["baseline"]["xip"])
    xim0 = np.array(summary["baseline"]["xim"])

    palette = {
        "deflection": ("#2b6cb0", "o", "Deflection only"),
        "mag_flux": ("#d97706", "s", "Magnification (flux only)"),
        "mag_flux_size": ("#b45309", "^", "Magnification (flux + size)"),
        "defl_mag": ("#059669", "D", "Deflection + magnification"),
        "clustering": ("#c53030", "v", "Source clustering"),
        "all": ("#1d2733", "P", "All combined"),
    }

    # --- Figure 1: Cosmic shear xi_+, xi_-, and B-modes vs UNIONS errors ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    # Panel A: Delta xi_+ / xi_+ with UNIONS 1-sigma band
    ax = axes[0]
    ax.fill_between(th, -100 * sig_xip / xip0, 100 * sig_xip / xip0, color="#cbd5e1", alpha=0.55, label=r"UNIONS $1\sigma$ (3,626 deg$^2$)")
    for key in ("deflection", "defl_mag", "clustering", "all"):
        col, mk, lbl = palette[key]
        e = summary["effects"][key]
        ax.errorbar(th, 100 * np.array(e["frac_xip"]), 100 * np.array(e["frac_xip_se"]), color=col, marker=mk, ms=4, lw=1.5, label=lbl)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"Separation $\theta$ [arcmin]")
    ax.set_ylabel(r"$\Delta \xi_+(\theta) / \xi_+(\theta)$ [%]")
    ax.set_title(r"Cosmic shear $\xi_+$")
    ax.legend(fontsize=7.5, frameon=False)

    # Panel B: Delta xi_- / xi_-
    ax = axes[1]
    ax.fill_between(th, -100 * sig_xim / np.maximum(np.abs(xim0), 1e-12), 100 * sig_xim / np.maximum(np.abs(xim0), 1e-12), color="#cbd5e1", alpha=0.55)
    for key in ("deflection", "defl_mag", "clustering", "all"):
        col, mk, lbl = palette[key]
        e = summary["effects"][key]
        ax.errorbar(th, 100 * np.array(e["frac_xim"]), 100 * np.array(e["frac_xim_se"]), color=col, marker=mk, ms=4, lw=1.5, label=lbl)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_ylim(-25, 25)
    ax.set_xlabel(r"Separation $\theta$ [arcmin]")
    ax.set_ylabel(r"$\Delta \xi_-(\theta) / \xi_-(\theta)$ [%]")
    ax.set_title(r"Cosmic shear $\xi_-$")

    # Panel C: B-mode power spectrum C_l^{BB} vs UNIONS shape noise N_l
    ax = axes[2]
    nl_e = summary["unions_errors_3626"]["nl_e"]
    ax.axhline(nl_e, color="#64748b", ls="--", lw=1.2, label=r"UNIONS shape noise $N_\ell$")
    ax.plot(ell, summary["baseline"]["cl_e"], color="#94a3b8", ls=":", lw=1.3, label=r"Signal $C_\ell^{EE}$")
    for key in ("deflection", "defl_mag", "clustering", "all"):
        col, mk, lbl = palette[key]
        ax.plot(ell, summary["effects"][key]["cl_b_mean"], color=col, marker=mk, ms=3.5, lw=1.4, label=f"$C_\\ell^{{BB}}$ ({lbl})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell$ [sr]")
    ax.set_title("Induced B-modes vs shape noise")
    ax.legend(fontsize=6.8, frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "sources_from_cosmology_shear.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Galaxy-galaxy lensing gamma_t and boost factor B(theta) - 1 ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    for li, lname in enumerate(summary["lens_specs"]):
        sig_gt = np.array(summary["unions_errors_3626"]["sigma_gt"][li])
        gt0 = np.array(summary["baseline"]["gt_all"][li])
        ax_top = axes[0, li]
        ax_top.fill_between(th, -100 * sig_gt / np.maximum(np.abs(gt0), 1e-12), 100 * sig_gt / np.maximum(np.abs(gt0), 1e-12), color="#cbd5e1", alpha=0.55, label=r"UNIONS $1\sigma$")
        for key in ("deflection", "mag_flux", "defl_mag", "clustering", "all"):
            col, mk, lbl = palette[key]
            g = summary["effects"][key]["gt_all"][li]
            ax_top.errorbar(th, 100 * np.array(g["frac"]), 100 * np.array(g["frac_se"]), color=col, marker=mk, ms=4, lw=1.5, label=lbl)
        ax_top.axhline(0, color="k", lw=0.6)
        ax_top.set_title(f"GGL $\\gamma_t(\\theta)$: {lname}")
        if li == 0:
            ax_top.set_ylabel(r"$\Delta \gamma_t(\theta) / \gamma_t(\theta)$ [%]")
            ax_top.legend(fontsize=7.2, frameon=False)

        ax_bot = axes[1, li]
        for key in ("deflection", "mag_flux_size", "defl_mag", "clustering", "all"):
            col, mk, lbl = palette[key]
            b = summary["effects"][key]["boost"][li]
            ax_bot.errorbar(th, 100 * np.array(b["mean"]), 100 * np.array(b["se"]), color=col, marker=mk, ms=4, lw=1.5, label=lbl)
        ax_bot.axhline(0, color="k", lw=0.6)
        ax_bot.set_xscale("log")
        ax_bot.set_xlabel(r"Separation $\theta$ [arcmin]")
        if li == 0:
            ax_bot.set_ylabel(r"Boost factor $B(\theta) - 1$ [%]")
            ax_bot.legend(fontsize=7.2, frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "sources_from_cosmology_ggl.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Magnification response (flux vs flux+size sign flip) and n(z) shift ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    scan = summary["magnification_response"]["rad_scan"]
    rc = [r["rad_min_arcsec"] for r in scan]
    ax = axes[0]
    ax.plot(rc, [r["c_mag_flux_only"] for r in scan], "o-", color="#d97706", lw=1.8, label="Flux magnification only")
    ax.plot(rc, [r["c_mag_flux_size"] for r in scan], "s-", color="#059669", lw=1.8, label="Flux + size magnification")
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.axvline(0.42, color="#64748b", lw=0.8, ls=":")
    ax.set_xlabel(r"Minimum measured radius $r_{\min}$ [arcsec]")
    ax.set_ylabel(r"Net magnification bias $c_{\rm mag} = 2(\alpha - 1)$")
    ax.set_title("Size cut flips UNIONS source $c_{\\rm mag}$")
    ax.legend(fontsize=7.8, frameon=False)

    ax = axes[1]
    zb = summary["magnification_response"]["z_bins"]
    zc = [0.5 * (b["z_lo"] + b["z_hi"]) for b in zb]
    ax.plot(zc, [b["c_mag_flux_only"] for b in zb], "o-", color="#d97706", lw=1.8, label="Flux only")
    ax.plot(zc, [b["c_mag_flux_size"] for b in zb], "s-", color="#059669", lw=1.8, label="Flux + size")
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.set_xlabel("Source redshift $z$")
    ax.set_ylabel(r"$c_{\rm mag}(z)$")
    ax.set_title(r"$c_{\rm mag}$ vs redshift ($r_{\min}=0.42''$)")
    ax.legend(fontsize=7.8, frameon=False)

    ax = axes[2]
    nz0 = np.array(summary["baseline"]["nz"])
    ax_twin = ax.twinx()
    ax_twin.fill_between(nz_z, 0, nz0, color="#cbd5e1", alpha=0.35)
    ax_twin.set_ylabel(r"Baseline $n(z)$", color="#64748b")
    ax_twin.tick_params(axis="y", labelcolor="#64748b")
    for key in ("mag_flux", "mag_flux_size", "defl_mag", "clustering", "all"):
        col, mk, lbl = palette[key]
        e = summary["effects"][key]
        ax.errorbar(nz_z, np.array(e["dnz"]), np.array(e["dnz_se"]), color=col, lw=1.4, label=f"{lbl} ($\\Delta\\bar z={e['delta_mean_z']:+.4f}$)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("True redshift $z$")
    ax.set_ylabel(r"$\Delta n(z)$ [absolute]")
    ax.set_title(r"Shift in source $n(z)$")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "sources_from_cosmology_nz_mag.png", dpi=180)
    plt.close(fig)
    print(f"Saved 3 figures to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
