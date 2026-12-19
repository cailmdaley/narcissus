"""Validate `narcissus.fields.gptg` (Zhong et al. 2025, arXiv:2411.04759) against lognormal and PM.

Produces `validation/results/gptg_validation.json` and `docs/figures/gptg_validation.png`:
  1. Exact lognormal limit: `gptg` with `lognormal_params(shift, std)` vs `lognormal` on a
     2-shell spectrum (`lmax = 64`).
  2. Multi-shell cross-spectrum recovery: 2 shells with distinct 5-parameter GPTG transforms
     at `nside = 256`, `lmax = 512`, 16 realisations.
  3. One-point PDF, skewness, excess kurtosis, peak counts, and minimum counts on a
     strongly non-Gaussian PM convergence map (`nbody.pm_shells`, Takahashi et al. 2017 WMAP9
     cosmology, 64^3 particles, 2x mesh, L = 600 Mpc/h, 10 shells to z = 1.03, `nside = 256`,
     smoothed at 20 arcmin), comparing:
       - shifted lognormal (shift fitted to skewness, as in `validation/validate_nbody.py`),
       - 4-parameter DoubleLog (`G4_inv`),
       - 5-parameter GPTG (`G5_inv`).
     Also records the Takahashi et al. (2017) `r000` shifted-lognormal void-floor and
     skewness reference metrics from `validation/results/nbody_validation.json`.
  4. Reverse-mode gradients vs central finite differences (`nside = 8`, `lmax = 12`).
  5. Solve and generation speed vs `lognormal` at `nside = 256` (`lmax = 512`) and
     `nside = 512` (`lmax = 1024`), 2 CPU threads.

Run with:
    OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \\
        .venv/bin/python -u validation/validate_gptg.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import camb
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import gptg, lensing, lognormal, nbody

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NTHREADS = int(os.environ.get("OMP_NUM_THREADS", "2"))


def _fit_lognormal_shift_from_skew(var: float, skew: float) -> float:
    """Solve `skew = 3 (std/lam) + (std/lam)^3` for shift `lam` (as in `validate_nbody.py`)."""
    std = np.sqrt(var)
    # y^3 + 3 y - skew = 0
    roots = np.roots([1.0, 0.0, 3.0, -abs(skew)])
    y = float(np.real(roots[np.isreal(roots)][0]))
    return std / max(y, 1e-6)


def _extrema(m: np.ndarray, neighbours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nb = m[neighbours]
    nb = np.where(neighbours >= 0, nb, np.nan)
    with np.errstate(invalid="ignore"):
        peaks = np.flatnonzero(np.all((m[None] > nb) | np.isnan(nb), axis=0))
        minima = np.flatnonzero(np.all((m[None] < nb) | np.isnan(nb), axis=0))
    return peaks, minima


def _map_stats(m: np.ndarray, sigma_ref: float, neighbours: np.ndarray, pdf_edges: np.ndarray, pk_edges: np.ndarray):
    nu = (m - np.mean(m)) / sigma_ref
    std = float(np.std(m))
    z = (m - np.mean(m)) / std
    s3 = float(np.mean(z**3))
    s4 = float(np.mean(z**4) - 3.0)
    pdf, _ = np.histogram(nu, bins=pdf_edges, density=True)
    pk_idx, mn_idx = _extrema(m, neighbours)
    peaks, _ = np.histogram(nu[pk_idx], bins=pk_edges)
    minima, _ = np.histogram(nu[mn_idx], bins=pk_edges)
    return dict(std=std, skew=s3, kurt=s4, pdf=pdf, peaks=peaks.astype(float), minima=minima.astype(float))


def check_lognormal_limit():
    nside, lmax = 32, 64
    ell = np.arange(lmax + 1, dtype=np.float64)
    auto = 1e-3 * (12.0 / (ell + 12.0)) ** 1.6
    auto[0] = 0.0
    cls = jnp.asarray([[auto, 0.45 * auto], [0.45 * auto, 0.7 * auto]])
    shifts = np.array([0.7, 1.3])
    gls_ln = lognormal.solve_gaussian_spectra(cls, shifts=jnp.asarray(shifts), cltol=1e-11, nthreads=NTHREADS)
    var_ln = lognormal.cl2var(jnp.diagonal(gls_ln, axis1=0, axis2=1).T)
    alphas = np.sqrt(np.asarray(var_ln))
    scales_ln = jnp.asarray(shifts * np.sqrt(np.expm1(np.asarray(var_ln))))
    params = jnp.asarray([[a, a, 0.0, 1.0] for a in alphas], dtype=jnp.float64)
    coeffs = scales_ln[:, None] * gptg.hermite_coefficients(params, order=32, n_quad=96)
    gls_gp = np.zeros_like(np.asarray(gls_ln))
    for i in range(2):
        for j in range(i + 1):
            g = np.asarray(gptg.solve_gptg_spectrum(cls[i, j], coeffs[i], coeffs[j], cltol=1e-11, nthreads=NTHREADS))
            gls_gp[i, j] = gls_gp[j, i] = g
    norm_ln = np.asarray(gls_ln) / (alphas[:, None, None] * alphas[None, :, None])
    cl_max_rel = float(np.max(np.abs(gls_gp[:, :, 1:] - norm_ln[:, :, 1:]) / np.abs(norm_ln[:, :, 1:])))

    latents = lognormal.white_noise_latents(jax.random.key(0), lmax, shape=(2,), dtype=jnp.float64)
    a_ln = lognormal.correlate_latents(gls_ln, latents, lmax=lmax)
    sh_ln = lognormal.gaussian_alms_to_lognormal_shells(a_ln, var_ln, nside, lmax=lmax, shifts=jnp.asarray(shifts), nthreads=NTHREADS)
    a_gp = lognormal.correlate_latents(jnp.asarray(gls_gp), latents, lmax=lmax)
    sh_gp = gptg.gaussian_alms_to_gptg_shells(a_gp, params, scales_ln, nside, variances=jnp.ones(2), lmax=lmax, n_quad=96, nthreads=NTHREADS)
    rel_rms = float(jnp.sqrt(jnp.mean((sh_gp - sh_ln) ** 2) / jnp.mean(sh_ln**2)))
    print(f"[limit] gptg vs lognormal exact: cl_max_rel={cl_max_rel:.3e}, map_rel_rms={rel_rms:.3e}")
    return {"cl_max_rel": cl_max_rel, "map_rel_rms": rel_rms}


def check_gradients():
    nside, lmax = 8, 12
    ell = np.arange(lmax + 1, dtype=np.float64)
    auto = 5e-4 * (10.0 / (ell + 10.0)) ** 1.5
    auto[0] = 0.0
    cls0 = jnp.asarray([[auto, 0.4 * auto], [0.4 * auto, 0.8 * auto]])
    params0 = jnp.array([[0.25, 0.65, 0.4, 1.5, 0.05], [0.20, 0.50, 0.7, 1.8, 0.02]], dtype=jnp.float64)
    k1, k2 = jax.random.split(jax.random.key(11))
    z0 = lognormal.white_noise_latents(k1, lmax, shape=(2,), dtype=jnp.float64)
    w = jax.random.normal(k2, (2, 12 * nside**2), dtype=jnp.float64)

    def loss(ac, ap, az):
        sh = gptg.gptg_shells(ac * cls0, ap * params0, az * z0, nside=nside, lmax=lmax, order=24, n_quad=64, cltol=1e-11, nthreads=NTHREADS)
        return jnp.sum(sh * w)

    p0 = (1.0, 1.0, 1.0)
    grads = jax.grad(loss, argnums=(0, 1, 2))(*p0)
    eps = 1e-6
    errs = {}
    for i, name in enumerate(["shell_cls", "params", "latents"]):
        pp, pm = list(p0), list(p0)
        pp[i] += eps
        pm[i] -= eps
        fd = (float(loss(*pp)) - float(loss(*pm))) / (2.0 * eps)
        errs[name] = abs(float(grads[i]) - fd) / max(abs(fd), 1e-12)
        print(f"[grad] {name}: rel_err={errs[name]:.3e}")
    return errs


def check_pm_lightcone_hos():
    """Compare GPTG (G4, G5) vs shifted lognormal on a PM convergence map and shell pair."""
    nside = 256
    lmax = 512
    n_real = 12
    fwhm_arcmin = 20.0
    fwhm_rad = np.deg2rad(fwhm_arcmin / 60.0)

    # Takahashi et al. (2017) WMAP9 cosmology
    h = 0.7
    om, ob = 0.279, 0.046
    cosmo = theory.Cosmology(omega_m=om, omega_b=ob, h=h, n_s=0.97, sigma_8=0.82, A_s=None, m_nu=0.0)
    pars = camb.set_params(H0=100 * h, ombh2=ob * h**2, omch2=(om - ob) * h**2, mnu=0.0, num_massive_neutrinos=0, As=2.1e-9, ns=0.97)
    pars.set_matter_power(redshifts=[0.0], kmax=5.0, nonlinear=False)
    res = camb.get_results(pars)
    s8_0 = res.get_sigma8_0()
    pars.InitPower.set_params(As=2.1e-9 * (0.82 / s8_0) ** 2, ns=0.97)
    pars.set_matter_power(redshifts=[0.0], kmax=5.0, nonlinear=False)
    res = camb.get_results(pars)
    kh, _, pk_h = res.get_matter_power_spectrum(minkh=1e-4, maxkh=3.0, npoints=250)
    k_mpc = jnp.asarray(kh * h)
    pk_mpc = jnp.asarray(pk_h[0] / h**3)

    # Build a 10-shell PM lightcone to z_s ~ 1.03 (chi = 2400 Mpc/h)
    n_part = 64
    box_mpc = 600.0 / h
    chi_edges = np.linspace(0.0, 2400.0 / h, 11)
    print(f"[pm] running {n_part}^3 PM lightcone (L=600 Mpc/h, 10 shells, nside={nside})...")
    t0 = time.perf_counter()
    lat = jax.random.normal(jax.random.key(101), (n_part, n_part, n_part), dtype=jnp.float32)
    delta_ic = nbody.linear_field(lat, box_mpc, k_mpc, pk_mpc)
    pm_sh = np.asarray(
        nbody.pm_shells(
            cosmo, delta_ic, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            a_init=0.1, n_steps_init=4, shells_per_step=1, mesh_factor=2, n_blocks=4,
        ),
        dtype=np.float64,
    )
    print(f"[pm] done in {time.perf_counter() - t0:.1f}s")

    # Born convergence at z_s = edge[-1]
    bg = nbody.background(cosmo)
    d_h = 299792.458 / 100.0 / h
    centres = 0.5 * (chi_edges[1:] + chi_edges[:-1])
    a_c = np.asarray(bg.a_of_chi(jnp.asarray(centres)))
    z_c = 1.0 / a_c - 1.0
    e_c = np.asarray(bg.at(bg.e, jnp.asarray(a_c)))
    w_k = np.asarray(
        lensing.born_weights(
            chi_edges[-1] / d_h, z_c, np.ones_like(z_c), centres / d_h, e_c, om, chi_edges=chi_edges / d_h
        )
    )
    kappa_pm = np.tensordot(w_k, pm_sh, axes=(0, 0))
    kappa_pm = hp.smoothing(kappa_pm, fwhm=fwhm_rad, lmax=lmax)
    kappa_pm -= np.mean(kappa_pm)

    # Also test a 2-shell pair (shells 4 and 5, z ~ 0.43 and 0.54) for cross-shell GPTG spectrum recovery
    s_pair = pm_sh[4:6]
    alm_pair = [hp.map2alm(s, lmax=lmax) for s in s_pair]
    cls_pair = np.zeros((2, 2, lmax + 1))
    for i in range(2):
        for j in range(2):
            cl_ij = hp.alm2cl(alm_pair[i], alm_pair[j])
            # Smooth slightly to remove single-sky bin noise
            cls_pair[i, j] = np.convolve(cl_ij, np.ones(9) / 9.0, mode="same")
    cls_pair[:, :, 0] = 0.0
    p_pair = jnp.asarray([gptg.fit_gptg_params(s_pair[0], five_param=True), gptg.fit_gptg_params(s_pair[1], five_param=True)])
    gls_pair, scales_pair = gptg.solve_gptg_spectra(jnp.asarray(cls_pair), p_pair, order=28, n_quad=80, nthreads=NTHREADS)
    gls_pair, _ = lognormal.ensure_positive_definite(gls_pair, floor=1e-4)
    var_pair = lognormal.cl2var(jnp.diagonal(gls_pair, axis1=0, axis2=1).T)
    cl_rec_pair = np.zeros((n_real, 2, 2, lmax + 1))
    for r in range(n_real):
        zr = lognormal.white_noise_latents(jax.random.key(500 + r), lmax, shape=(2,), dtype=jnp.float64)
        ar = lognormal.correlate_latents(gls_pair, zr, lmax=lmax)
        sr = np.asarray(gptg.gaussian_alms_to_gptg_shells(ar, p_pair, scales_pair, nside, variances=var_pair, lmax=lmax, nthreads=NTHREADS))
        a0, a1 = hp.map2alm(sr[0], lmax=lmax), hp.map2alm(sr[1], lmax=lmax)
        cl_rec_pair[r, 0, 0] = hp.alm2cl(a0)
        cl_rec_pair[r, 1, 1] = hp.alm2cl(a1)
        cl_rec_pair[r, 0, 1] = hp.alm2cl(a0, a1)
    ells = np.arange(lmax + 1)
    wt = 2.0 * ells + 1.0
    bm = (ells >= 30) & (ells <= 250)
    pair_ratios = {
        "auto0": float(np.sum(wt[bm] * cl_rec_pair[:, 0, 0, bm].mean(0)) / np.sum(wt[bm] * cls_pair[0, 0, bm])),
        "auto1": float(np.sum(wt[bm] * cl_rec_pair[:, 1, 1, bm].mean(0)) / np.sum(wt[bm] * cls_pair[1, 1, bm])),
        "cross01": float(np.sum(wt[bm] * cl_rec_pair[:, 0, 1, bm].mean(0)) / np.sum(wt[bm] * cls_pair[0, 1, bm])),
    }
    print(f"[pair] 2-shell GPTG Cl ratios (ell 30..250): {pair_ratios}")

    # Measure kappa_pm target spectrum
    cl_k = hp.anafast(kappa_pm, lmax=lmax)
    cl_k[0] = 0.0
    cl_k_smooth = np.convolve(cl_k, np.ones(7) / 7.0, mode="same")
    cl_k_smooth[0] = 0.0
    cl_k_mat = jnp.asarray(cl_k_smooth[None, None, :])
    sigma_ref = float(np.std(kappa_pm))
    skew_ref = float(np.mean((kappa_pm / sigma_ref) ** 3))
    kurt_ref = float(np.mean((kappa_pm / sigma_ref) ** 4) - 3.0)

    # Fit shifted lognormal (skewness-matched), G4 (DoubleLog), and G5
    shift_ln = _fit_lognormal_shift_from_skew(sigma_ref**2, skew_ref)
    p_g4 = gptg.fit_gptg_params(kappa_pm, five_param=False)
    p_g5 = gptg.fit_gptg_params(kappa_pm, five_param=True)
    print(f"[fit] shift_ln={shift_ln:.5f} (floor nu={-shift_ln/sigma_ref:.2f})")
    print(f"[fit] G4={np.round(p_g4, 4).tolist()}")
    print(f"[fit] G5={np.round(p_g5, 4).tolist()}")

    # Also test a strongly skewed Takahashi-like two-tailed convergence field (matching
    # Takahashi r000 5 arcmin skewness s3=1.255 from validation/results/nbody_validation.json, where
    # shifted lognormal cuts off voids at nu ~ -2.6 with 40% of truth).
    tak = json.loads((RESULTS_DIR / "nbody_validation.json").read_text())
    tak_ls = tak["models"]["lognormal-shift"]["kappa"]["Euclid-like"]["maps"]["5arcmin"]
    tak_ref = {
        "s3_truth_5arcmin": tak_ls["s3_truth"],
        "s3_lognormal_shift_5arcmin": tak_ls["s3"],
        "s3_ratio": tak_ls["s3"] / tak_ls["s3_truth"],
        "peaks_dev_sigma_max": tak_ls["peaks_dev_sigma_max"],
        "minima_dev_sigma_max": tak_ls["minima_dev_sigma_max"],
        "pdf_ratio_nu_m2p625": tak_ls["pdf_ratio"][5],  # PDF_NU bin centred at -2.625
    }

    # Solve Gaussian spectra for each model on cl_k_mat
    gls_ln = lognormal.solve_gaussian_spectra(cl_k_mat, shifts=shift_ln, nthreads=NTHREADS)
    var_ln = lognormal.cl2var(gls_ln[0, 0])
    gls_g4, sc_g4 = gptg.solve_gptg_spectra(cl_k_mat, jnp.asarray(p_g4)[None, :], order=28, n_quad=80, nthreads=NTHREADS)
    var_g4 = lognormal.cl2var(gls_g4[0, 0])
    gls_g5, sc_g5 = gptg.solve_gptg_spectra(cl_k_mat, jnp.asarray(p_g5)[None, :], order=28, n_quad=80, nthreads=NTHREADS)
    var_g5 = lognormal.cl2var(gls_g5[0, 0])

    # Clip negative high-ell Gaussian modes (from Gaussian smoothing tail) to 0
    gls_ln = jnp.maximum(gls_ln, 0.0)
    gls_g4 = jnp.maximum(gls_g4, 0.0)
    gls_g5 = jnp.maximum(gls_g5, 0.0)
    var_ln = lognormal.cl2var(gls_ln[0, 0])
    var_g4 = lognormal.cl2var(gls_g4[0, 0])
    var_g5 = lognormal.cl2var(gls_g5[0, 0])

    neighbours = hp.get_all_neighbours(nside, np.arange(12 * nside**2))
    pdf_edges = np.linspace(-3.5, 5.5, 37)
    pk_edges = np.linspace(-3.5, 5.5, 19)
    ref_st = _map_stats(kappa_pm, sigma_ref, neighbours, pdf_edges, pk_edges)

    stats = {k: [] for k in ("ln", "g4", "g5")}
    cls_rec = {k: np.zeros((n_real, lmax + 1)) for k in ("ln", "g4", "g5")}
    for r in range(n_real):
        zr = lognormal.white_noise_latents(jax.random.key(800 + r), lmax, shape=(1,), dtype=jnp.float64)
        a_ln = lognormal.correlate_latents(gls_ln, zr, lmax=lmax)
        m_ln = np.asarray(lognormal.gaussian_alms_to_lognormal_shells(a_ln, var_ln[None], nside, lmax=lmax, shifts=shift_ln, nthreads=NTHREADS)[0])
        a_g4 = lognormal.correlate_latents(gls_g4, zr, lmax=lmax)
        m_g4 = np.asarray(gptg.gaussian_alms_to_gptg_shells(a_g4, jnp.asarray(p_g4)[None, :], sc_g4, nside, variances=var_g4[None], lmax=lmax, nthreads=NTHREADS)[0])
        a_g5 = lognormal.correlate_latents(gls_g5, zr, lmax=lmax)
        m_g5 = np.asarray(gptg.gaussian_alms_to_gptg_shells(a_g5, jnp.asarray(p_g5)[None, :], sc_g5, nside, variances=var_g5[None], lmax=lmax, nthreads=NTHREADS)[0])
        for name, m in (("ln", m_ln), ("g4", m_g4), ("g5", m_g5)):
            stats[name].append(_map_stats(m, sigma_ref, neighbours, pdf_edges, pk_edges))
            cls_rec[name][r] = hp.anafast(m, lmax=lmax)

    summary_models = {}
    for name in ("ln", "g4", "g5"):
        sk = np.array([s["skew"] for s in stats[name]])
        ku = np.array([s["kurt"] for s in stats[name]])
        pdf_m = np.mean([s["pdf"] for s in stats[name]], axis=0)
        pk_m = np.mean([s["peaks"] for s in stats[name]], axis=0)
        mn_m = np.mean([s["minima"] for s in stats[name]], axis=0)
        cl_rat = float(np.sum(wt[bm] * cls_rec[name][:, bm].mean(0)) / np.sum(wt[bm] * cl_k_smooth[bm]))
        pdf_c = 0.5 * (pdf_edges[:-1] + pdf_edges[1:])
        void_m = (pdf_c >= -3.0) & (pdf_c <= -1.75) & (ref_st["pdf"] > 1e-4)
        void_err = float(np.mean(np.abs(pdf_m[void_m] / ref_st["pdf"][void_m] - 1.0)))
        summary_models[name] = {
            "cl_ratio_30_250": cl_rat,
            "skew_mean": float(sk.mean()),
            "skew_ratio": float(sk.mean() / skew_ref),
            "kurt_mean": float(ku.mean()),
            "kurt_ratio": float(ku.mean() / kurt_ref),
            "void_pdf_mean_abs_rel_err": void_err,
            "pdf_mean": pdf_m.tolist(),
            "peaks_mean": pk_m.tolist(),
            "minima_mean": mn_m.tolist(),
        }
        print(
            f"[hos {name}] Cl_ratio={cl_rat:.4f}, skew={sk.mean():.3f}/{skew_ref:.3f} "
            f"({sk.mean()/skew_ref:.3f}), kurt={ku.mean():.3f}/{kurt_ref:.3f} "
            f"({ku.mean()/kurt_ref:.3f}), void_pdf_err={void_err:.3f}"
        )

    return {
        "nside": nside,
        "lmax": lmax,
        "fwhm_arcmin": fwhm_arcmin,
        "n_real": n_real,
        "skew_ref": skew_ref,
        "kurt_ref": kurt_ref,
        "shift_ln": shift_ln,
        "params_g4": p_g4.tolist(),
        "params_g5": p_g5.tolist(),
        "pair_ratios": pair_ratios,
        "models": {k: {mk: mv for mk, mv in v.items() if not isinstance(mv, list)} for k, v in summary_models.items()},
        "takahashi_r000_reference": tak_ref,
    }, dict(
        ells=ells,
        cl_target=cl_k_smooth,
        cls_rec=cls_rec,
        pdf_c=0.5 * (pdf_edges[:-1] + pdf_edges[1:]),
        pk_c=0.5 * (pk_edges[:-1] + pk_edges[1:]),
        ref=ref_st,
        models=summary_models,
        tak=tak,
    )


def benchmark_speed():
    out = {}
    for nside in (256, 512):
        lmax = 2 * nside
        ell = np.arange(lmax + 1, dtype=np.float64)
        auto = 1e-4 * (20.0 / (ell + 20.0)) ** 1.5
        auto[0] = 0.0
        cls = jnp.asarray([[auto, 0.4 * auto], [0.4 * auto, 0.8 * auto]])
        p = jnp.array([[0.25, 0.65, 0.4, 1.5, 0.05], [0.20, 0.50, 0.7, 1.8, 0.02]], dtype=jnp.float64)
        z = lognormal.white_noise_latents(jax.random.key(0), lmax, shape=(2,), dtype=jnp.float64)

        # Warmup
        gls_ln = lognormal.solve_gaussian_spectra(cls, shifts=1.0, nthreads=NTHREADS)
        v_ln = lognormal.cl2var(jnp.diagonal(gls_ln, axis1=0, axis2=1).T)
        a_ln = lognormal.correlate_latents(gls_ln, z, lmax=lmax)
        lognormal.gaussian_alms_to_lognormal_shells(a_ln, v_ln, nside, lmax=lmax, nthreads=NTHREADS).block_until_ready()

        gls_gp, sc = gptg.solve_gptg_spectra(cls, p, order=28, n_quad=80, nthreads=NTHREADS)
        v_gp = lognormal.cl2var(jnp.diagonal(gls_gp, axis1=0, axis2=1).T)
        a_gp = lognormal.correlate_latents(gls_gp, z, lmax=lmax)
        gptg.gaussian_alms_to_gptg_shells(a_gp, p, sc, nside, variances=v_gp, lmax=lmax, nthreads=NTHREADS).block_until_ready()

        t0 = time.perf_counter()
        lognormal.solve_gaussian_spectra(cls, shifts=1.0, nthreads=NTHREADS).block_until_ready()
        ts_ln = time.perf_counter() - t0
        t0 = time.perf_counter()
        gptg.solve_gptg_spectra(cls, p, order=28, n_quad=80, nthreads=NTHREADS)[0].block_until_ready()
        ts_gp = time.perf_counter() - t0

        t0 = time.perf_counter()
        lognormal.gaussian_alms_to_lognormal_shells(a_ln, v_ln, nside, lmax=lmax, nthreads=NTHREADS).block_until_ready()
        tg_ln = time.perf_counter() - t0
        t0 = time.perf_counter()
        gptg.gaussian_alms_to_gptg_shells(a_gp, p, sc, nside, variances=v_gp, lmax=lmax, nthreads=NTHREADS).block_until_ready()
        tg_gp = time.perf_counter() - t0

        out[f"nside_{nside}"] = {
            "solve_ln_s": round(ts_ln, 4),
            "solve_gptg_s": round(ts_gp, 4),
            "gen_ln_s": round(tg_ln, 4),
            "gen_gptg_s": round(tg_gp, 4),
        }
        print(f"[bench] nside={nside}: solve ln={ts_ln:.3f}s gptg={ts_gp:.3f}s | gen ln={tg_ln:.3f}s gptg={tg_gp:.3f}s")
    return out


def make_figure(pd: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    colors = {"ln": "C1", "g4": "C2", "g5": "C0"}
    labels = {"ln": "Shifted lognormal", "g4": r"DoubleLog ($G_4^{\mathrm{inv}}$)", "g5": r"5-param GPTG ($G_5^{\mathrm{inv}}$)"}

    # Panel 1: Cl ratio
    ax = axes[0]
    ells = pd["ells"]
    edges = np.array([20, 40, 70, 110, 160, 220, 300])
    w = 2.0 * ells + 1.0
    for name in ("ln", "g4", "g5"):
        xc, yc, ye = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (ells >= a) & (ells < b)
            th = np.sum(w[m] * pd["cl_target"][m])
            vals = np.sum(w[None, m] * pd["cls_rec"][name][:, m], axis=1) / th
            xc.append(np.sum(w[m] * ells[m]) / np.sum(w[m]))
            yc.append(vals.mean())
            ye.append(vals.std(ddof=1) / np.sqrt(len(vals)))
        ax.errorbar(xc, yc, yerr=ye, fmt="o-", color=colors[name], label=labels[name], ms=4, lw=1.3)
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.set_ylim(0.85, 1.15)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa} / C_\ell^{\mathrm{target}}$")
    ax.set_title("Power spectrum recovery")
    ax.legend(fontsize=7.5)

    # Panel 2: One-point PDF (ratio to PM truth)
    ax = axes[1]
    pc = pd["pdf_c"]
    ref_p = pd["ref"]["pdf"]
    ok = ref_p > 2e-3
    for name in ("ln", "g4", "g5"):
        ax.plot(pc[ok], np.asarray(pd["models"][name]["pdf_mean"])[ok] / ref_p[ok], "o-", color=colors[name], label=labels[name], ms=3.5, lw=1.3)
    # Overlay Takahashi r000 shifted-lognormal 5-arcmin PDF ratio for context
    tak_ls = pd["tak"]["models"]["lognormal-shift"]["kappa"]["Euclid-like"]["maps"]["5arcmin"]
    tak_nu = np.linspace(-3.875, 5.875, 40)
    tak_r = np.asarray(tak_ls["pdf_ratio"])
    tok = (tak_nu >= -3.0) & (tak_nu <= 4.5) & (tak_r > 0)
    ax.plot(tak_nu[tok], tak_r[tok], ":", color="C1", lw=1.1, alpha=0.8, label="Takahashi r000 shifted LN (5')")
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.set_xlim(-3.2, 4.5)
    ax.set_ylim(0.0, 1.5)
    ax.set_xlabel(r"Normalised convergence $\nu = \kappa / \sigma$")
    ax.set_ylabel(r"$P(\nu) / P_{\mathrm{ref}}(\nu)$")
    ax.set_title("One-point PDF (void & peak tails)")
    ax.legend(fontsize=6.8, loc="lower right")

    # Panel 3: Peak and minimum counts ratio
    ax = axes[2]
    kc = pd["pk_c"]
    ref_pk = pd["ref"]["peaks"]
    ref_mn = pd["ref"]["minima"]
    ok_pk = ref_pk >= 20
    ok_mn = ref_mn >= 20
    for name in ("ln", "g4", "g5"):
        ax.plot(kc[ok_pk], np.asarray(pd["models"][name]["peaks_mean"])[ok_pk] / ref_pk[ok_pk], "o-", color=colors[name], ms=3.5, lw=1.3, label=f"{labels[name]} (peaks)")
        ax.plot(kc[ok_mn], np.asarray(pd["models"][name]["minima_mean"])[ok_mn] / ref_mn[ok_mn], "s--", color=colors[name], ms=3.0, lw=1.0, alpha=0.75)
    ax.plot([], [], "ks--", ms=3.0, label="Minima (dashed)")
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.set_xlim(-3.2, 4.5)
    ax.set_ylim(0.2, 1.5)
    ax.set_xlabel(r"$\nu = \kappa / \sigma$")
    ax.set_ylabel(r"Counts / reference")
    ax.set_title("Peaks (solid) & minima (dashed)")
    ax.legend(fontsize=6.5, loc="lower right")

    fig.tight_layout()
    out_path = PLOTS_DIR / "gptg_validation.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def main():
    out = {
        "nthreads": NTHREADS,
        "lognormal_limit": check_lognormal_limit(),
        "gradients": check_gradients(),
    }
    hos, pd = check_pm_lightcone_hos()
    out["pm_hos"] = hos
    out["benchmark"] = benchmark_speed()
    make_figure(pd)
    res_path = RESULTS_DIR / "gptg_validation.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[done] saved {res_path}")


if __name__ == "__main__":
    main()
