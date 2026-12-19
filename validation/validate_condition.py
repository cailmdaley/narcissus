"""Validation and comparison of Hoffman-Ribak vs gradient-based lognormal conditioning.

Runs two experiments and saves metrics (`validation/results/condition_metrics.json`) and
figures (`docs/condition_*.png`):

1. Hoffman-Ribak exactness & legacy comparison:
   - Ensemble validation of per-ell conditional mean and covariance against analytic
     formulas on realistic 5-shell CAMB Planck18 spectra (lmax=128, lmax_cond=64, N=500).
   - Value-for-value numerical comparison against `dcsbi/glass_sim.py` and `dr1_cmbx`'s
     two-pass external-field formula.

2. Masked, noisy lognormal convergence conditioning (nside=256 and nside=512):
   Compares on the exact same masked noisy lognormal Born convergence map:
   Modes (deterministic zero-latent reconstructions, apples-to-apples):
   - `HR-masked (mean)`: harmonic Wiener mean on `map2alm(M * d)`
   - `HR-fullsky (mean)`: oracle harmonic Wiener mean on unmasked noisy map
   - `G-MAP`: gradient-based MAP on masked linear Gaussian forward model
   - `LN-MAP`: gradient-based MAP on masked nonlinear lognormal forward model
   Ensembles of constrained realizations (paired white-noise latents):
   - `HR-masked`: naive harmonic Hoffman-Ribak on `map2alm(M * d)`
   - `HR-masked-resid`: steelman harmonic HR masking pixel residual `M * (d - d_sim)`
   - `HR-fullsky`: oracle harmonic Hoffman-Ribak on unmasked noisy map
   - `G-RTO->LN`: gradient-based RTO on linear Gaussian model, mapped through lognormal
   - `LN-RTO`: gradient-based RTO (perturbed-data MAP) on nonlinear lognormal model
   Measures inside/outside/boundary/peak residuals, mean offsets, cross-correlation
   r(ell) with truth, small-scale C_ell, skewness, shell-mean Jacobian bias, and wall time.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import camb
import glass
import glass.ext.camb
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib
from cosmology.compat.camb import Cosmology

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import condition, lensing, lognormal, sht

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
DOCS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
DOCS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def setup_planck_shells(lmax: int, n_shells: int = 5, ncorr: int = 3, z_source: float = 1.5, nthreads: int = 4):
    """Planck18 flat LCDM CAMB matter shell C_ell and Born weights to source plane z_source."""
    pars = camb.set_params(
        H0=67.36,
        ombh2=0.02237,
        omch2=0.1200,
        mnu=0.06,
        omk=0.0,
        ns=0.9649,
        As=2.1e-9,
        halofit_version="mead2020",
    )
    cosmo = Cosmology(camb.get_background(pars))
    zb = glass.distance_grid(cosmo, 0.0, z_source, num=n_shells + 1)
    shells = glass.linear_windows(zb)
    cls_raw = glass.ext.camb.matter_cls(pars, lmax, shells, limber=True)
    cls_glass = glass.discretized_cls(cls_raw, lmax=lmax, ncorr=ncorr)

    cls_mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i, j, cl in glass.enumerate_spectra(cls_glass):
        if len(cl) > 0:
            cls_mat[i, j, : len(cl)] = cl
            cls_mat[j, i, : len(cl)] = cl

    z_eff = np.array([w.zeff for w in shells] + [z_source], dtype=np.float64)
    w_lens = np.array(
        [float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells] + [0.0],
        dtype=np.float64,
    )
    chi = np.array(
        [cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff],
        dtype=np.float64,
    )
    h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff], dtype=np.float64)
    wmat = np.asarray(
        lensing.born_weights_matrix(
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            float(cosmo.Omega_m0),
        )
    )
    born_weights = wmat[-1, :n_shells].copy()

    gls = np.asarray(
        lognormal.solve_gaussian_spectra(jnp.asarray(cls_mat), ncorr=ncorr, cltol=1e-10, nthreads=nthreads)
    )
    variances = np.asarray(lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T))
    cl_kk_ln = np.einsum("i,j,ijl->l", born_weights, born_weights, cls_mat)
    cl_kk_g = np.einsum("i,j,ijl->l", born_weights, born_weights, gls)
    return {
        "n_shells": n_shells,
        "ncorr": ncorr,
        "z_eff": z_eff[:n_shells],
        "born_weights": born_weights,
        "cls_mat": cls_mat,
        "gls": gls,
        "variances": variances,
        "cl_kk_ln": cl_kk_ln,
        "cl_kk_g": cl_kk_g,
    }


def make_survey_mask(nside: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extragalactic cap (~31.6% sky) with 5 circular 5-6 deg holes + 4 deg boundary strips."""
    npix = sht.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    mask = (theta < np.deg2rad(70.0)).astype(np.float64)

    holes = [
        (np.deg2rad(30.0), np.deg2rad(40.0), np.deg2rad(6.0)),
        (np.deg2rad(45.0), np.deg2rad(120.0), np.deg2rad(6.0)),
        (np.deg2rad(35.0), np.deg2rad(210.0), np.deg2rad(6.0)),
        (np.deg2rad(50.0), np.deg2rad(300.0), np.deg2rad(6.0)),
        (np.deg2rad(20.0), np.deg2rad(165.0), np.deg2rad(5.0)),
    ]
    vec_pix = np.stack(hp.pix2vec(nside, np.arange(npix)), axis=-1)
    hole_dist_min = np.full(npix, np.pi)
    for th_h, ph_h, rad_h in holes:
        vh = np.array(hp.ang2vec(th_h, ph_h))
        ang = np.arccos(np.clip(vec_pix @ vh, -1.0, 1.0))
        mask[ang < rad_h] = 0.0
        hole_dist_min = np.minimum(hole_dist_min, np.abs(ang - rad_h))

    edge_dist = np.minimum(np.abs(theta - np.deg2rad(70.0)), hole_dist_min)
    near_in = (mask > 0.5) & (edge_dist < np.deg2rad(4.0))
    near_out = (mask < 0.5) & (edge_dist < np.deg2rad(4.0))
    return mask, near_in, near_out


def skewness(x: np.ndarray) -> float:
    xc = x - np.mean(x)
    s2 = np.mean(xc**2)
    if s2 <= 0:
        return 0.0
    return float(np.mean(xc**3) / (s2**1.5))


def bin_spectrum(cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ell = np.arange(len(cl))
    centers = []
    vals = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ell >= lo) & (ell < hi)
        if np.any(m):
            w = 2 * ell[m] + 1
            centers.append(np.sum(w * ell[m]) / np.sum(w))
            vals.append(np.sum(w * cl[m]) / np.sum(w))
    return np.array(centers), np.array(vals)


def filter_map_lowpass(m: np.ndarray, lmax_cut: int, lmax: int, nside: int, nthreads: int = 4) -> np.ndarray:
    """Smooth low-pass filter ell <= lmax_cut (10-ell cosine taper, zero monopole)."""
    alm = sht.map2alm(jnp.asarray(m), lmax, spin=0, niter=3, nthreads=nthreads)
    ell = np.arange(lmax + 1, dtype=np.float64)
    fl = np.where(ell <= lmax_cut, 1.0, 0.0)
    taper = (ell > lmax_cut - 10) & (ell <= lmax_cut)
    fl[taper] = 0.5 * (1.0 + np.cos(np.pi * (ell[taper] - (lmax_cut - 10)) / 10.0))
    fl[0] = 0.0
    return np.asarray(sht.alm2map(sht.almxfl(alm, jnp.asarray(fl), lmax=lmax), nside, lmax=lmax, nthreads=nthreads))


def filter_map_highpass(m: np.ndarray, lmin_cut: int, lmax: int, nside: int, nthreads: int = 4) -> np.ndarray:
    alm = sht.map2alm(jnp.asarray(m), lmax, spin=0, niter=3, nthreads=nthreads)
    ell = np.arange(lmax + 1, dtype=np.float64)
    fl = np.where(ell >= lmin_cut, 1.0, 0.0)
    return np.asarray(sht.alm2map(sht.almxfl(alm, jnp.asarray(fl), lmax=lmax), nside, lmax=lmax, nthreads=nthreads))


def run_hr_validation(setup: dict) -> dict:
    """Part 1: Ensemble conditional mean/covariance check & value-for-value legacy check."""
    lmax = 128
    lmax_cond = 64
    n_shells = setup["n_shells"]
    ncorr = setup["ncorr"]
    gls = setup["gls"][:, :, : lmax + 1].copy()
    gls[:, :, :2] = 0.0
    bw = setup["born_weights"]

    cl_k = np.einsum("i,j,ijl->l", bw, bw, gls)
    n_ell = np.full(lmax + 1, cl_k[40], dtype=np.float64)
    n_ell[:2] = 0.0

    rng = np.random.default_rng(1234)
    n_real = (lmax + 1) ** 2
    z_true = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    n_true = jnp.asarray(rng.standard_normal((n_real,)))
    a_true = lognormal.correlate_latents(jnp.asarray(gls), z_true, lmax=lmax, ncorr=ncorr)
    ell_alm, m_alm = sht.alm_ell_m(lmax)
    u_n = sht.real_to_complex_alm(n_true, lmax)
    d_obs = jnp.einsum("s,sp->p", jnp.asarray(bw), a_true) + u_n * jnp.sqrt(jnp.asarray(n_ell))[ell_alm]

    ops = condition.condition_hr_operators(
        jnp.asarray(gls),
        obs_weights=jnp.asarray(bw),
        noise_cov=jnp.asarray(n_ell),
        lmin=2,
        lmax_cond=lmax_cond,
        ncorr=ncorr,
    )
    gain_l = np.moveaxis(np.asarray(ops.gain), -1, 0)
    mu_ana = np.einsum("ps,p->sp", gain_l[ell_alm, :, 0], np.asarray(d_obs))
    cov_ana = np.asarray(ops.cond_cov)

    dcsbi_path = Path(os.environ.get("DCSBI_GLASS_SIM", "../data-conditioned-sbi/src/dcsbi/glass_sim.py"))
    spec = importlib.util.spec_from_file_location("dcsbi.glass_sim", dcsbi_path)
    dcsbi_mod = importlib.util.module_from_spec(spec)
    pkg = types.ModuleType("dcsbi")
    pkg.__path__ = [str(dcsbi_path.parent)]
    cosmo_stub = types.ModuleType("dcsbi.cosmology")
    cosmo_stub.CosmologyEmulator = object
    cosmo_stub.s8_to_sigma8 = lambda om, s8: s8
    sys.modules.setdefault("dcsbi", pkg)
    sys.modules["dcsbi.cosmology"] = cosmo_stub
    sys.modules["dcsbi.glass_sim"] = dcsbi_mod
    spec.loader.exec_module(dcsbi_mod)

    class _ZeroRng:
        def standard_normal(self, shape):
            return np.zeros(shape, dtype=np.float64)

    mu_dcsbi = dcsbi_mod._draw_multivariate_alms(
        np.moveaxis(gls, -1, 0),
        lmax,
        _ZeroRng(),
        constrained_lmax=lmax_cond,
        d_lm_obs=np.asarray(d_obs)[None, :],
        w_partner=bw[None, :],
        n_ell_partner=n_ell[:, None],
    )
    mu_zero = np.asarray(
        condition.condition_hr(
            jnp.asarray(gls),
            d_obs,
            jnp.zeros((n_shells, n_real)),
            obs_weights=jnp.asarray(bw),
            noise_cov=jnp.asarray(n_ell),
            noise_latents=jnp.zeros((n_real,)),
            lmin=2,
            lmax_cond=lmax_cond,
            ncorr=ncorr,
        )
    )
    dcsbi_mean_max_abs = float(np.max(np.abs(mu_zero - mu_dcsbi)))
    dcsbi_mean_rel = float(np.linalg.norm(mu_zero - mu_dcsbi) / np.linalg.norm(mu_dcsbi))

    n_ens = 500
    draw_jit = jax.jit(
        lambda z, nz: condition.condition_hr(
            jnp.asarray(gls),
            d_obs,
            z,
            obs_weights=jnp.asarray(bw),
            noise_cov=jnp.asarray(n_ell),
            noise_latents=nz,
            lmin=2,
            lmax_cond=lmax_cond,
            ncorr=ncorr,
        )
    )
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    nz0 = jnp.asarray(rng.standard_normal((n_real,)))
    _ = draw_jit(z0, nz0).block_until_ready()
    t0 = time.perf_counter()
    samples = np.empty((n_ens, n_shells, sht.nalm(lmax)), dtype=np.complex128)
    for r in range(n_ens):
        zr = jnp.asarray(rng.standard_normal((n_shells, n_real)))
        nzr = jnp.asarray(rng.standard_normal((n_real,)))
        samples[r] = np.asarray(draw_jit(zr, nzr))
    t_hr_per_draw = (time.perf_counter() - t0) / n_ens

    mean_emp = samples.mean(axis=0)
    resid = samples - mean_emp[None, :, :]
    mode_w = np.where(m_alm == 0, 1.0, 2.0)

    cov_emp = np.zeros((n_shells, n_shells, lmax + 1))
    cov_z_all = []
    mean_chi2_red = np.zeros(lmax + 1)
    for l in range(2, lmax + 1):
        idx = np.where(ell_alm == l)[0]
        dof_l = 2 * l + 1
        c_ana = cov_ana[:, :, l]
        c_e = np.einsum("p,nsp,ntp->st", mode_w[idx], np.conj(resid[:, :, idx]), resid[:, :, idx]).real / (
            (n_ens - 1) * dof_l
        )
        cov_emp[:, :, l] = c_e
        n_eff = (n_ens - 1) * dof_l
        se = np.sqrt((c_ana * c_ana + np.outer(np.diag(c_ana), np.diag(c_ana))) / n_eff)
        z_mat = (c_e - c_ana) / se
        cov_z_all.append(z_mat[np.triu_indices(n_shells)])
        dm = mean_emp[:, idx] - mu_ana[:, idx]
        inv_c = np.linalg.inv(c_ana)
        q = np.sum(mode_w[idx] * np.real(np.einsum("sp,sr,rp->p", np.conj(dm), inv_c, dm)))
        mean_chi2_red[l] = (n_ens * q) / (n_shells * dof_l)

    cov_z_flat = np.concatenate(cov_z_all)
    var_k_emp = np.einsum("i,j,ijl->l", bw, bw, cov_emp)
    var_k_ana = np.einsum("i,j,ijl->l", bw, bw, cov_ana)
    var_k_prior = np.einsum("i,j,ijl->l", bw, bw, gls)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ells = np.arange(2, lmax + 1)
    ax = axes[0]
    ax.plot(ells, var_k_ana[2:] / var_k_prior[2:], "k-", label=r"Analytic $C_{\rm cond}^{\kappa\kappa}/C_{\rm prior}^{\kappa\kappa}$")
    ax.plot(ells, var_k_emp[2:] / var_k_prior[2:], "C0.", ms=3.5, alpha=0.8, label=f"Empirical HR ($N={n_ens}$)")
    ax.axvline(lmax_cond, color="C3", ls="--", label=rf"$\ell_{{\rm cond}}={lmax_cond}$")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Conditional / prior variance")
    ax.set_title(r"Projected $\kappa$ conditional variance")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ratio = var_k_emp[2:] / var_k_ana[2:]
    se_ratio = np.sqrt(2.0 / ((n_ens - 1) * (2 * ells + 1)))
    ax.fill_between(ells, 1.0 - se_ratio, 1.0 + se_ratio, color="gray", alpha=0.25, label=r"$\pm 1\sigma_{\rm MC}$")
    ax.fill_between(ells, 1.0 - 2 * se_ratio, 1.0 + 2 * se_ratio, color="gray", alpha=0.12, label=r"$\pm 2\sigma_{\rm MC}$")
    ax.plot(ells, ratio, "C0-", label="Emp / Analytic")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.axvline(lmax_cond, color="C3", ls="--")
    ax.set_ylim(0.95, 1.05)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Ratio $\hat{C}_{\rm cond} / C_{\rm cond}^{\rm analytic}$")
    ax.set_title("Conditional variance recovery per $\\ell$")
    ax.legend(fontsize=8)

    ax = axes[2]
    xs = np.linspace(-4, 4, 200)
    ax.hist(
        cov_z_flat,
        bins=35,
        density=True,
        alpha=0.7,
        color="C0",
        label=f"All $(i,j,\\ell)$ cov pulls\nmean={np.mean(cov_z_flat):+.3f}, std={np.std(cov_z_flat):.3f}",
    )
    ax.plot(xs, np.exp(-0.5 * xs**2) / np.sqrt(2 * np.pi), "k--", label=r"$\mathcal{N}(0, 1)$")
    ax.set_xlabel(r"Normalized pull $z$")
    ax.set_ylabel("Density")
    ax.set_title(f"Covariance pulls ({len(cov_z_flat)} entries)")
    ax.legend(fontsize=8.5)

    fig.suptitle(f"Hoffman-Ribak validation (5 CAMB shells, lmax={lmax}, lmax_cond={lmax_cond}, N={n_ens})")
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "condition_hr_validation.png")
    plt.close(fig)

    return {
        "lmax": lmax,
        "lmax_cond": lmax_cond,
        "n_ens": n_ens,
        "dcsbi_mean_max_abs": dcsbi_mean_max_abs,
        "dcsbi_mean_rel_err": dcsbi_mean_rel,
        "t_hr_per_draw_s": t_hr_per_draw,
        "cov_pull_mean": float(np.mean(cov_z_flat)),
        "cov_pull_std": float(np.std(cov_z_flat)),
        "cov_pull_max_abs": float(np.max(np.abs(cov_z_flat))),
        "mean_chi2_red_avg": float(np.mean(mean_chi2_red[2:])),
        "kappa_var_ratio_mean_cond": float(np.mean(ratio[: lmax_cond - 1])),
        "kappa_var_ratio_mean_uncond": float(np.mean(ratio[lmax_cond - 1 :])),
    }


def run_masked_experiment(
    nside: int,
    lmax: int,
    n_ens: int,
    nthreads: int = 8,
    seed_truth: int = 2026,
    maxiter: int = 80,
) -> dict:
    """Part 2: Masked noisy lognormal convergence MAP & RTO vs harmonic HR at given nside."""
    print(f"\n=== Masked lognormal experiment: nside={nside}, lmax={lmax}, n_ens={n_ens} ===", flush=True)
    setup = setup_planck_shells(lmax, n_shells=5, ncorr=3, z_source=1.5, nthreads=nthreads)
    n_shells = setup["n_shells"]
    ncorr = setup["ncorr"]
    gls_j = jnp.asarray(setup["gls"])
    vars_j = jnp.asarray(setup["variances"])
    bw_j = jnp.asarray(setup["born_weights"])
    npix = sht.nside2npix(nside)
    n_real = (lmax + 1) ** 2

    mask, near_in, near_out = make_survey_mask(nside)
    f_sky = float(np.mean(mask))
    m_in = mask > 0.5
    m_out = ~m_in

    ell_eq = 100
    n_ell_val = float(setup["cl_kk_ln"][ell_eq])
    omega_pix = 4.0 * np.pi / npix
    sigma_pix = float(np.sqrt(n_ell_val / omega_pix))
    inv_var = mask / (sigma_pix**2)
    n_ell_arr = np.full(lmax + 1, n_ell_val, dtype=np.float64)
    n_ell_arr[:2] = 0.0

    rng_truth = np.random.default_rng(seed_truth)
    z_true = jnp.asarray(rng_truth.standard_normal((n_shells, n_real)))
    kappa_true = np.asarray(
        condition.forward_convergence_map(
            z_true, gls_j, vars_j, bw_j, nside, lmax=lmax, ncorr=ncorr, model="lognormal", nthreads=nthreads
        )
    )
    pix_noise_true = sigma_pix * rng_truth.standard_normal(npix)
    kappa_noisy_full = kappa_true + pix_noise_true
    data_masked = mask * kappa_noisy_full

    print(
        f"  f_sky={f_sky:.3f}, N_ell={n_ell_val:.3e} (SNR=1 at l={ell_eq}), "
        f"sigma_pix={sigma_pix:.4f}, std(kappa_true)={np.std(kappa_true):.4f}, "
        f"skew(kappa_true)={skewness(kappa_true):.3f}",
        flush=True,
    )

    # Pre-compile forward and value_and_grad functions
    fwd_ln_jit = jax.jit(
        lambda z: condition.forward_convergence_map(
            z, gls_j, vars_j, bw_j, nside, lmax=lmax, ncorr=ncorr, model="lognormal", nthreads=nthreads
        )
    )
    fwd_g_jit = jax.jit(
        lambda z: condition.forward_convergence_map(
            z, gls_j, vars_j, bw_j, nside, lmax=lmax, ncorr=ncorr, model="gaussian", nthreads=nthreads
        )
    )
    fwd_g_shells_jit = jax.jit(
        lambda z: jnp.stack(
            [
                sht.alm2map(a, nside, lmax=lmax, spin=0, nthreads=nthreads)
                for a in lognormal.correlate_latents(gls_j, z, lmax=lmax, ncorr=ncorr)
            ],
            axis=0,
        )
    )
    vg_ln = condition.make_map_value_and_grad(
        gls_j, vars_j, bw_j, nside, lmax=lmax, ncorr=ncorr, model="lognormal", nthreads=nthreads
    )
    vg_g = condition.make_map_value_and_grad(
        gls_j, vars_j, bw_j, nside, lmax=lmax, ncorr=ncorr, model="gaussian", nthreads=nthreads
    )

    # Warmup JIT compilation for every function so all reported wall times are steady-state
    zeros_z = jnp.zeros((n_shells, n_real))
    zeros_p = jnp.zeros(npix)
    t_c0 = time.perf_counter()
    _ = vg_ln(zeros_z, jnp.asarray(data_masked), jnp.asarray(inv_var), zeros_z, zeros_p)[0].block_until_ready()
    t_compile_ln = time.perf_counter() - t_c0
    _ = vg_g(zeros_z, jnp.asarray(data_masked), jnp.asarray(inv_var), zeros_z, zeros_p)[0].block_until_ready()
    _ = fwd_ln_jit(zeros_z).block_until_ready()
    _ = fwd_g_jit(zeros_z).block_until_ready()
    _ = fwd_g_shells_jit(zeros_z).block_until_ready()

    # --- Deterministic modes (apples-to-apples, zero latent noise!) ---
    z_ln_map, info_ln_map = condition.solve_map_latents(
        jnp.asarray(data_masked),
        jnp.asarray(inv_var),
        gls_j,
        vars_j,
        bw_j,
        nside,
        lmax=lmax,
        ncorr=ncorr,
        model="lognormal",
        maxiter=maxiter,
        gtol=1e-4,
        nthreads=nthreads,
        _vg_fn=vg_ln,
    )
    kappa_ln_map = np.asarray(fwd_ln_jit(z_ln_map))
    # Verify MAP uniqueness from random non-zero init
    z_ln_map_alt, info_ln_map_alt = condition.solve_map_latents(
        jnp.asarray(data_masked),
        jnp.asarray(inv_var),
        gls_j,
        vars_j,
        bw_j,
        nside,
        init_latents=jnp.asarray(np.random.default_rng(seed_truth + 7).standard_normal((n_shells, n_real))),
        lmax=lmax,
        ncorr=ncorr,
        model="lognormal",
        maxiter=maxiter,
        gtol=1e-4,
        nthreads=nthreads,
        _vg_fn=vg_ln,
    )
    kappa_ln_map_alt = np.asarray(fwd_ln_jit(z_ln_map_alt))
    info_ln_map["uniqueness_rel_rms_vs_rand_init"] = float(
        np.sqrt(np.mean((kappa_ln_map_alt - kappa_ln_map) ** 2)) / np.sqrt(np.mean(kappa_ln_map**2))
    )
    info_ln_map["alt_nit"] = info_ln_map_alt["nit"]

    z_g_map, info_g_map = condition.solve_map_latents(
        jnp.asarray(data_masked),
        jnp.asarray(inv_var),
        gls_j,
        vars_j,
        bw_j,
        nside,
        lmax=lmax,
        ncorr=ncorr,
        model="gaussian",
        maxiter=maxiter,
        gtol=1e-4,
        nthreads=nthreads,
        _vg_fn=vg_g,
    )
    kappa_g_map = np.asarray(fwd_g_jit(z_g_map))
    print(
        f"  LN-MAP: nit={info_ln_map['nit']}, wall={info_ln_map['wall_s']:.2f}s, "
        f"uniq={info_ln_map['uniqueness_rel_rms_vs_rand_init']:.2e} | "
        f"G-MAP: nit={info_g_map['nit']}, wall={info_g_map['wall_s']:.2f}s",
        flush=True,
    )

    # Harmonic Wiener means (zero-latent HR) for exact apples-to-apples mode comparison
    alm_obs_masked = sht.map2alm(jnp.asarray(data_masked), lmax, spin=0, niter=3, nthreads=nthreads)
    alm_obs_full = sht.map2alm(jnp.asarray(kappa_noisy_full), lmax, spin=0, niter=3, nthreads=nthreads)
    n_ell_j = jnp.asarray(n_ell_arr)
    ops_hr = condition.condition_hr_operators(gls_j, obs_weights=bw_j, noise_cov=n_ell_j, lmin=2, ncorr=ncorr)
    gain_hr_l = jnp.moveaxis(ops_hr.gain, -1, 0)[:, :, 0]
    ell_alm_j = jnp.asarray(sht.alm_ell_m(lmax)[0])
    mask_j = jnp.asarray(mask)

    @jax.jit
    def hr_mean_gaussian_kappa(obs_alm):
        alms_c = condition.condition_hr(
            gls_j,
            obs_alm,
            zeros_z,
            obs_weights=bw_j,
            noise_cov=n_ell_j,
            noise_latents=jnp.zeros((n_real,)),
            lmin=2,
            ncorr=ncorr,
        )
        k_alm = jnp.einsum("s,sp->p", bw_j, alms_c)
        return sht.alm2map(k_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)

    kappa_hr_masked_mean = np.asarray(hr_mean_gaussian_kappa(alm_obs_masked))
    kappa_hr_full_mean = np.asarray(hr_mean_gaussian_kappa(alm_obs_full))

    @jax.jit
    def hr_sample_to_kappa(obs_alm, z_lat, n_lat):
        alms_c = condition.condition_hr(
            gls_j,
            obs_alm,
            z_lat,
            obs_weights=bw_j,
            noise_cov=n_ell_j,
            noise_latents=n_lat,
            lmin=2,
            ncorr=ncorr,
        )
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms_c, vars_j, nside, lmax=lmax, nthreads=nthreads
        )
        return jnp.einsum("s,sp->p", bw_j, deltas)

    @jax.jit
    def hr_masked_resid_to_kappa(z_lat, pix_noise_std):
        a_sim = lognormal.correlate_latents(gls_j, z_lat, lmax=lmax, ncorr=ncorr)
        k_sim_alm = jnp.einsum("s,sp->p", bw_j, a_sim)
        k_sim_map = sht.alm2map(k_sim_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)
        resid_map = mask_j * (jnp.asarray(data_masked) - k_sim_map - sigma_pix * pix_noise_std)
        resid_alm = sht.map2alm(resid_map, lmax, spin=0, niter=3, nthreads=nthreads)
        a_cond = a_sim + gain_hr_l[ell_alm_j].T * resid_alm[None, :]
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            a_cond, vars_j, nside, lmax=lmax, nthreads=nthreads
        )
        return jnp.einsum("s,sp->p", bw_j, deltas)

    # Warmup both HR JITs with exact call signatures
    _ = hr_sample_to_kappa(alm_obs_masked, zeros_z, jnp.zeros((n_real,))).block_until_ready()
    _ = hr_sample_to_kappa(alm_obs_full, zeros_z, jnp.zeros((n_real,))).block_until_ready()
    _ = hr_masked_resid_to_kappa(zeros_z, zeros_p).block_until_ready()

    # Ensemble draws
    methods = ["HR-masked", "HR-masked-resid", "HR-fullsky", "G-RTO->LN", "LN-RTO", "Unconstrained"]
    ens_maps = {m: np.empty((n_ens, npix), dtype=np.float64) for m in methods}
    timings = {m: [] for m in methods}
    nits = {"LN-RTO": [], "G-RTO->LN": []}
    g_mean_in = {"LN-RTO": [], "G-RTO->LN": []}
    g_mean_out = {"LN-RTO": [], "G-RTO->LN": []}

    rng_ens = np.random.default_rng(seed_truth + 1000)
    for k in range(n_ens):
        z_k = jnp.asarray(rng_ens.standard_normal((n_shells, n_real)))
        n_harm_k = jnp.asarray(rng_ens.standard_normal((n_real,)))
        n_pix_k = jnp.asarray(rng_ens.standard_normal(npix))

        t0 = time.perf_counter()
        ens_maps["Unconstrained"][k] = np.asarray(fwd_ln_jit(z_k).block_until_ready())
        timings["Unconstrained"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        ens_maps["HR-masked"][k] = np.asarray(hr_sample_to_kappa(alm_obs_masked, z_k, n_harm_k).block_until_ready())
        timings["HR-masked"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        ens_maps["HR-masked-resid"][k] = np.asarray(hr_masked_resid_to_kappa(z_k, n_pix_k).block_until_ready())
        timings["HR-masked-resid"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        ens_maps["HR-fullsky"][k] = np.asarray(hr_sample_to_kappa(alm_obs_full, z_k, n_harm_k).block_until_ready())
        timings["HR-fullsky"].append(time.perf_counter() - t0)

        z_grto, info_grto = condition.solve_map_latents(
            jnp.asarray(data_masked),
            jnp.asarray(inv_var),
            gls_j,
            vars_j,
            bw_j,
            nside,
            prior_mean=z_k,
            pix_noise_std=n_pix_k,
            lmax=lmax,
            ncorr=ncorr,
            model="gaussian",
            maxiter=maxiter,
            gtol=1e-4,
            nthreads=nthreads,
            _vg_fn=vg_g,
        )
        ens_maps["G-RTO->LN"][k] = np.asarray(fwd_ln_jit(z_grto).block_until_ready())
        timings["G-RTO->LN"].append(info_grto["wall_s"])
        nits["G-RTO->LN"].append(info_grto["nit"])
        g_shells_g = np.asarray(fwd_g_shells_jit(z_grto))
        g_mean_in["G-RTO->LN"].append(np.mean(g_shells_g[:, m_in], axis=1))
        g_mean_out["G-RTO->LN"].append(np.mean(g_shells_g[:, m_out], axis=1))

        z_lrto, info_lrto = condition.solve_map_latents(
            jnp.asarray(data_masked),
            jnp.asarray(inv_var),
            gls_j,
            vars_j,
            bw_j,
            nside,
            prior_mean=z_k,
            pix_noise_std=n_pix_k,
            lmax=lmax,
            ncorr=ncorr,
            model="lognormal",
            maxiter=maxiter,
            gtol=1e-4,
            nthreads=nthreads,
            _vg_fn=vg_ln,
        )
        ens_maps["LN-RTO"][k] = np.asarray(fwd_ln_jit(z_lrto).block_until_ready())
        timings["LN-RTO"].append(info_lrto["wall_s"])
        nits["LN-RTO"].append(info_lrto["nit"])
        g_shells_ln = np.asarray(fwd_g_shells_jit(z_lrto))
        g_mean_in["LN-RTO"].append(np.mean(g_shells_ln[:, m_in], axis=1))
        g_mean_out["LN-RTO"].append(np.mean(g_shells_ln[:, m_out], axis=1))

        if (k + 1) % max(1, n_ens // 4) == 0 or k == 0:
            print(
                f"  draw {k+1}/{n_ens}: LN-RTO nit={info_lrto['nit']} ({info_lrto['wall_s']:.2f}s), "
                f"G-RTO nit={info_grto['nit']} ({info_grto['wall_s']:.2f}s), "
                f"HR={timings['HR-masked'][-1]:.3f}s",
                flush=True,
            )

    # --- Diagnostics ---
    l_low = 100
    l_high = 150
    kappa_true_lp = filter_map_lowpass(kappa_true, l_low, lmax, nside, nthreads=nthreads)
    kappa_true_hp = filter_map_highpass(kappa_true, l_high, lmax, nside, nthreads=nthreads)
    # High-kappa peaks (> 2 sigma) inside mask on low-pass scale
    lp_std = float(np.std(kappa_true_lp[m_in]))
    m_peaks = m_in & (kappa_true_lp > 2.0 * lp_std)
    m_voids = m_in & (kappa_true_lp < -1.5 * lp_std)

    alm_true_in = np.asarray(sht.map2alm(jnp.asarray(mask * kappa_true), lmax, spin=0, niter=3, nthreads=nthreads))
    cl_true_in = hp.alm2cl(alm_true_in, lmax=lmax)
    edges = np.unique(np.round(np.geomspace(8, lmax + 1, 18)).astype(int))
    if edges[0] > 4:
        edges = np.concatenate([[4], edges])
    _, cl_theory_b = bin_spectrum(setup["cl_kk_ln"], edges)

    def _masked_r_ell(rec_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        alm_rec_in = np.asarray(sht.map2alm(jnp.asarray(mask * rec_map), lmax, spin=0, niter=3, nthreads=nthreads))
        cl_rr = hp.alm2cl(alm_rec_in, lmax=lmax)
        cl_rt = hp.alm2cl(alm_rec_in, alm_true_in, lmax=lmax)
        ells_b, b_rr = bin_spectrum(cl_rr, edges)
        _, b_rt = bin_spectrum(cl_rt, edges)
        _, b_tt = bin_spectrum(cl_true_in, edges)
        r_b = b_rt / np.sqrt(np.maximum(b_rr * b_tt, 1e-30))
        return ells_b, r_b, b_rr / f_sky

    def _out_cl(rec_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        alm_rec_out = np.asarray(
            sht.map2alm(jnp.asarray((1.0 - mask) * rec_map), lmax, spin=0, niter=3, nthreads=nthreads)
        )
        cl_rr = hp.alm2cl(alm_rec_out, lmax=lmax)
        ells_b, b_rr = bin_spectrum(cl_rr, edges)
        return ells_b, b_rr / (1.0 - f_sky)

    def _full_cl(rec_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        alm_rec = np.asarray(sht.map2alm(jnp.asarray(rec_map), lmax, spin=0, niter=3, nthreads=nthreads))
        return bin_spectrum(hp.alm2cl(alm_rec, lmax=lmax), edges)

    def _mode_stats(rec_map: np.ndarray) -> dict:
        lp = filter_map_lowpass(rec_map, l_low, lmax, nside, nthreads=nthreads)
        ells_b, r_in, cl_in = _masked_r_ell(rec_map)
        _, cl_out = _out_cl(rec_map)
        _, cl_full = _full_cl(rec_map)
        # Also compute mean-subtracted inside-mask residual (separating monopole offset from structure)
        diff_in = rec_map[m_in] - kappa_true[m_in]
        diff_lp_in = lp[m_in] - kappa_true_lp[m_in]
        return {
            "mean_in": float(np.mean(rec_map[m_in])),
            "mean_out": float(np.mean(rec_map[m_out])),
            "resid_rms_in": float(np.sqrt(np.mean(diff_in**2))),
            "resid_rms_in_centered": float(np.std(diff_in)),
            "resid_rms_out": float(np.sqrt(np.mean((rec_map[m_out] - kappa_true[m_out]) ** 2))),
            "resid_lp_rms_in": float(np.sqrt(np.mean(diff_lp_in**2))),
            "resid_lp_rms_in_centered": float(np.std(diff_lp_in)),
            "resid_lp_rms_out": float(np.sqrt(np.mean((lp[m_out] - kappa_true_lp[m_out]) ** 2))),
            "resid_lp_rms_edge_in": float(np.sqrt(np.mean((lp[near_in] - kappa_true_lp[near_in]) ** 2))),
            "resid_lp_rms_peaks": float(np.sqrt(np.mean((lp[m_peaks] - kappa_true_lp[m_peaks]) ** 2))),
            "resid_lp_rms_voids": float(np.sqrt(np.mean((lp[m_voids] - kappa_true_lp[m_voids]) ** 2))),
            "var_ratio_in": float(np.var(rec_map[m_in]) / np.var(kappa_true[m_in])),
            "var_ratio_out": float(np.var(rec_map[m_out]) / np.var(kappa_true[m_out])),
            "skew_full": skewness(rec_map),
            "skew_in": skewness(rec_map[m_in]),
            "skew_out": skewness(rec_map[m_out]),
            "r_ell_in": r_in.tolist(),
            "cl_in_ratio": (cl_in / cl_theory_b).tolist(),
            "cl_out_ratio": (cl_out / cl_theory_b).tolist(),
            "cl_full_ratio": (cl_full / cl_theory_b).tolist(),
        }

    ells_b, _, _ = _masked_r_ell(kappa_ln_map)
    modes_dict = {
        "LN-MAP": {"info": info_ln_map, **_mode_stats(kappa_ln_map)},
        "G-MAP": {"info": info_g_map, **_mode_stats(kappa_g_map)},
        "HR-masked-mean": _mode_stats(kappa_hr_masked_mean),
        "HR-fullsky-mean": _mode_stats(kappa_hr_full_mean),
    }
    # Expected LN-MAP zero-field offset: sum_s w_s * (exp(-var_s/2) - 1)
    expected_ln_map_out_offset = float(np.sum(setup["born_weights"] * np.expm1(-0.5 * setup["variances"])))

    summary = {
        "nside": nside,
        "lmax": lmax,
        "n_ens": n_ens,
        "nthreads": nthreads,
        "f_sky": f_sky,
        "ell_eq": ell_eq,
        "n_ell": n_ell_val,
        "sigma_pix": sigma_pix,
        "t_compile_ln_s": t_compile_ln,
        "expected_ln_map_out_offset": expected_ln_map_out_offset,
        "ells": ells_b.tolist(),
        "cl_theory_binned": cl_theory_b.tolist(),
        "truth": {
            "mean_in": float(np.mean(kappa_true[m_in])),
            "mean_out": float(np.mean(kappa_true[m_out])),
            "rms_in": float(np.sqrt(np.mean(kappa_true[m_in] ** 2))),
            "rms_out": float(np.sqrt(np.mean(kappa_true[m_out] ** 2))),
            "rms_lp_in": float(np.sqrt(np.mean(kappa_true_lp[m_in] ** 2))),
            "rms_lp_out": float(np.sqrt(np.mean(kappa_true_lp[m_out] ** 2))),
            "skew_full": skewness(kappa_true),
            "skew_in": skewness(kappa_true[m_in]),
            "skew_out": skewness(kappa_true[m_out]),
            "skew_hp_full": skewness(kappa_true_hp),
        },
        "modes": modes_dict,
        "methods": {},
    }

    for name in methods:
        arr = ens_maps[name]
        mean_m = arr.mean(axis=0)
        mean_lp = filter_map_lowpass(mean_m, l_low, lmax, nside, nthreads=nthreads)
        _, r_mean_in, _ = _masked_r_ell(mean_m)

        r_draws, cl_in_d, cl_out_d, cl_full_d = [], [], [], []
        res_in_d, res_out_d, res_lp_in_d, res_lp_out_d, res_lp_edge_d = [], [], [], [], []
        skew_full_d, skew_in_d, skew_out_d, skew_hp_in_d = [], [], [], []
        var_in_d, var_out_d, mean_in_d, mean_out_d = [], [], [], []

        for k in range(n_ens):
            mk = arr[k]
            mk_lp = filter_map_lowpass(mk, l_low, lmax, nside, nthreads=nthreads)
            mk_hp = filter_map_highpass(mk, l_high, lmax, nside, nthreads=nthreads)
            _, rk, cl_in_k = _masked_r_ell(mk)
            _, cl_full_k = _full_cl(mk)
            _, cl_out_k = _out_cl(mk)
            r_draws.append(rk)
            cl_in_d.append(cl_in_k)
            cl_out_d.append(cl_out_k)
            cl_full_d.append(cl_full_k)
            res_in_d.append(float(np.sqrt(np.mean((mk[m_in] - kappa_true[m_in]) ** 2))))
            res_out_d.append(float(np.sqrt(np.mean((mk[m_out] - kappa_true[m_out]) ** 2))))
            res_lp_in_d.append(float(np.sqrt(np.mean((mk_lp[m_in] - kappa_true_lp[m_in]) ** 2))))
            res_lp_out_d.append(float(np.sqrt(np.mean((mk_lp[m_out] - kappa_true_lp[m_out]) ** 2))))
            res_lp_edge_d.append(float(np.sqrt(np.mean((mk_lp[near_in] - kappa_true_lp[near_in]) ** 2))))
            skew_full_d.append(skewness(mk))
            skew_in_d.append(skewness(mk[m_in]))
            skew_out_d.append(skewness(mk[m_out]))
            skew_hp_in_d.append(skewness(mk_hp[m_in]))
            var_in_d.append(float(np.var(mk[m_in])))
            var_out_d.append(float(np.var(mk[m_out])))
            mean_in_d.append(float(np.mean(mk[m_in])))
            mean_out_d.append(float(np.mean(mk[m_out])))

        r_draws = np.array(r_draws)
        cl_in_d = np.array(cl_in_d)
        cl_out_d = np.array(cl_out_d)
        cl_full_d = np.array(cl_full_d)

        entry = {
            "wall_s_median": float(np.median(timings[name])),
            "wall_s_mean": float(np.mean(timings[name])),
            "wall_s_std": float(np.std(timings[name])),
            "nit_mean": float(np.mean(nits[name])) if name in nits else None,
            "mean_in": float(np.mean(mean_in_d)),
            "mean_out": float(np.mean(mean_out_d)),
            "mean_resid_rms_in": float(np.sqrt(np.mean((mean_m[m_in] - kappa_true[m_in]) ** 2))),
            "mean_resid_rms_out": float(np.sqrt(np.mean((mean_m[m_out] - kappa_true[m_out]) ** 2))),
            "mean_resid_lp_rms_in": float(np.sqrt(np.mean((mean_lp[m_in] - kappa_true_lp[m_in]) ** 2))),
            "mean_resid_lp_rms_out": float(np.sqrt(np.mean((mean_lp[m_out] - kappa_true_lp[m_out]) ** 2))),
            "mean_resid_lp_rms_edge_in": float(np.sqrt(np.mean((mean_lp[near_in] - kappa_true_lp[near_in]) ** 2))),
            "draw_resid_rms_in": float(np.mean(res_in_d)),
            "draw_resid_rms_out": float(np.mean(res_out_d)),
            "draw_resid_lp_rms_in": float(np.mean(res_lp_in_d)),
            "draw_resid_lp_rms_out": float(np.mean(res_lp_out_d)),
            "draw_resid_lp_rms_edge_in": float(np.mean(res_lp_edge_d)),
            "var_ratio_in": float(np.mean(var_in_d) / np.var(kappa_true[m_in])),
            "var_ratio_out": float(np.mean(var_out_d) / np.var(kappa_true[m_out])),
            "skew_full_mean": float(np.mean(skew_full_d)),
            "skew_full_sem": float(np.std(skew_full_d, ddof=1) / np.sqrt(n_ens)),
            "skew_in_mean": float(np.mean(skew_in_d)),
            "skew_in_sem": float(np.std(skew_in_d, ddof=1) / np.sqrt(n_ens)),
            "skew_out_mean": float(np.mean(skew_out_d)),
            "skew_out_sem": float(np.std(skew_out_d, ddof=1) / np.sqrt(n_ens)),
            "skew_hp_in_mean": float(np.mean(skew_hp_in_d)),
            "skew_hp_in_sem": float(np.std(skew_hp_in_d, ddof=1) / np.sqrt(n_ens)),
            "r_mean_in": r_mean_in.tolist(),
            "r_draw_in_mean": np.mean(r_draws, axis=0).tolist(),
            "r_draw_in_sem": (np.std(r_draws, axis=0, ddof=1) / np.sqrt(n_ens)).tolist(),
            "cl_in_ratio_mean": (np.mean(cl_in_d, axis=0) / cl_theory_b).tolist(),
            "cl_in_ratio_sem": (np.std(cl_in_d, axis=0, ddof=1) / np.sqrt(n_ens) / cl_theory_b).tolist(),
            "cl_out_ratio_mean": (np.mean(cl_out_d, axis=0) / cl_theory_b).tolist(),
            "cl_out_ratio_sem": (np.std(cl_out_d, axis=0, ddof=1) / np.sqrt(n_ens) / cl_theory_b).tolist(),
            "cl_full_ratio_mean": (np.mean(cl_full_d, axis=0) / cl_theory_b).tolist(),
            "cl_full_ratio_sem": (np.std(cl_full_d, axis=0, ddof=1) / np.sqrt(n_ens) / cl_theory_b).tolist(),
        }
        if name in g_mean_in:
            entry["g_shell_mean_in"] = np.mean(g_mean_in[name], axis=0).tolist()
            entry["g_shell_mean_out"] = np.mean(g_mean_out[name], axis=0).tolist()
            # Predicted multiplicative power boost exp(2 * g_mean_in) weighted by born_weights^2 * cl
            gm_in = np.mean(g_mean_in[name], axis=0)
            gm_out = np.mean(g_mean_out[name], axis=0)
            w2 = setup["born_weights"] ** 2 * setup["variances"]
            entry["predicted_cl_boost_in"] = float(np.sum(w2 * np.exp(2.0 * gm_in)) / np.sum(w2))
            entry["predicted_cl_boost_out"] = float(np.sum(w2 * np.exp(2.0 * gm_out)) / np.sum(w2))
        summary["methods"][name] = entry

    print(
        f"  LN-MAP mean_out={modes_dict['LN-MAP']['mean_out']:+.5f} (analytic -0.5*sum(w*var)={expected_ln_map_out_offset:+.5f})\n"
        f"  LN-RTO g_shell_mean_in={[round(x, 4) for x in summary['methods']['LN-RTO']['g_shell_mean_in']]} "
        f"-> pred C_l boost in={summary['methods']['LN-RTO']['predicted_cl_boost_in']:.4f}, "
        f"out={summary['methods']['LN-RTO']['predicted_cl_boost_out']:.4f}\n"
        f"  G-RTO  g_shell_mean_in={[round(x, 4) for x in summary['methods']['G-RTO->LN']['g_shell_mean_in']]}",
        flush=True,
    )

    # --- Plot A: Maps & large-scale residuals ---
    fig = plt.figure(figsize=(15, 10.5))
    lp_ln_map = filter_map_lowpass(kappa_ln_map, l_low, lmax, nside, nthreads=nthreads)
    lp_hr = filter_map_lowpass(ens_maps["HR-masked"][0], l_low, lmax, nside, nthreads=nthreads)
    lp_rto = filter_map_lowpass(ens_maps["LN-RTO"][0], l_low, lmax, nside, nthreads=nthreads)
    lp_grto = filter_map_lowpass(ens_maps["G-RTO->LN"][0], l_low, lmax, nside, nthreads=nthreads)
    vmax_lp = float(np.percentile(np.abs(kappa_true_lp), 99.2))
    panels = [
        (kappa_true_lp, rf"Truth $\kappa_{{\rm LN}}$ ($\ell\leq {l_low}$, nside={nside})", "RdBu_r", vmax_lp),
        (filter_map_lowpass(data_masked, l_low, lmax, nside, nthreads=nthreads), rf"Observed masked noisy $M\cdot d$ ($f_{{\rm sky}}={f_sky:.2f}$)", "RdBu_r", vmax_lp),
        (lp_ln_map, rf"LN-MAP ($\ell\leq 100$): negative offset {modes_dict['LN-MAP']['mean_out']:+.4f} outside", "RdBu_r", vmax_lp),
        (lp_grto, r"G-RTO$\to$LN draw 0 ($\ell\leq 100$): matches inside, unbiased outside", "RdBu_r", vmax_lp),
        (lp_hr - kappa_true_lp, rf"HR-masked draw 0 $-$ Truth (var out={summary['methods']['HR-masked']['var_ratio_out']:.2f}$\times$)", "RdBu_r", vmax_lp),
        (lp_rto - kappa_true_lp, rf"LN-RTO draw 0 $-$ Truth (RMS in={summary['methods']['LN-RTO']['draw_resid_lp_rms_in']:.4f})", "RdBu_r", vmax_lp),
    ]
    for idx, (mp, title, cmap, vmax) in enumerate(panels, start=1):
        hp.mollview(
            mp,
            fig=fig.number,
            sub=(3, 2, idx),
            title=title,
            cmap=cmap,
            min=-vmax,
            max=vmax,
            margins=(0.02, 0.04, 0.02, 0.05),
            cbar=True,
        )
    fig.suptitle(f"Masked lognormal convergence conditioning maps (nside={nside}, lmax={lmax})", y=0.99)
    fig.savefig(DOCS_DIR / f"condition_maps_nside{nside}.png")
    plt.close(fig)

    # --- Plot B: Apples-to-apples Mode r(ell), Single-Draw r(ell), Power Spectrum (in & out) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    palette = {
        "HR-masked": ("C3", "--", "s"),
        "HR-masked-resid": ("C1", "-.", "^"),
        "HR-fullsky": ("0.45", ":", "d"),
        "G-RTO->LN": ("C2", "--", "v"),
        "LN-RTO": ("C0", "-", "o"),
        "LN-MAP": ("C4", "-", "P"),
        "G-MAP": ("C2", "-.", "X"),
        "Unconstrained": ("k", ":", None),
    }

    _, cl_ln_b = bin_spectrum(setup["cl_kk_ln"], edges)
    w_ana = cl_ln_b / (cl_ln_b + n_ell_val)

    # Panel 1: Deterministic modes r(ell) inside mask (zero finite-N dilution!)
    ax = axes[0, 0]
    mode_curves = [
        ("HR-fullsky-mean", "0.45", ":", "d", "HR-fullsky (Wiener oracle)"),
        ("LN-MAP", "C4", "-", "P", "LN-MAP (lognormal mode)"),
        ("G-MAP", "C2", "--", "v", "G-MAP (masked Gaussian mode)"),
        ("HR-masked-mean", "C3", "-.", "s", "HR-masked (harmonic Wiener)"),
    ]
    for mkey, col, ls, mk, label in mode_curves:
        y = np.array(modes_dict[mkey]["r_ell_in"])
        ax.plot(ells_b, y, color=col, ls=ls, marker=mk, ms=3.8, label=label)
    ax.plot(ells_b, np.sqrt(w_ana), "k--", alpha=0.55, label=r"Full-sky $\sqrt{W_\ell}$")
    ax.axvline(ell_eq, color="gray", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel(r"Cross-correlation $r(\ell)$ with truth")
    ax.set_title("Deterministic posterior modes $r(\\ell)$ inside mask")
    ax.legend(loc="lower left")

    # Panel 2: Single constrained sample r(ell) inside mask
    ax = axes[0, 1]
    for name in ["HR-fullsky", "LN-RTO", "G-RTO->LN", "HR-masked-resid", "HR-masked"]:
        col, ls, mk = palette[name]
        y = np.array(summary["methods"][name]["r_draw_in_mean"])
        ye = np.array(summary["methods"][name]["r_draw_in_sem"])
        ax.errorbar(ells_b, y, yerr=ye, color=col, ls=ls, marker=mk, ms=3.5, label=name)
    ax.plot(ells_b, w_ana, "k--", alpha=0.55, label=r"Full-sky $W_\ell$")
    ax.axvline(ell_eq, color="gray", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel(r"Single-draw $r(\ell)$ with truth")
    ax.set_title("Individual constrained sample $r(\\ell)$ inside mask")
    ax.legend(loc="lower left")

    # Panel 3: Inside-mask power spectrum ratio
    ax = axes[1, 0]
    for name in ["Unconstrained", "LN-RTO", "G-RTO->LN", "HR-masked-resid", "HR-masked", "LN-MAP"]:
        col, ls, mk = palette[name]
        if name == "LN-MAP":
            y = np.array(modes_dict["LN-MAP"]["cl_in_ratio"])
            ax.plot(ells_b, y, color=col, ls=ls, marker=mk, ms=3.8, label="LN-MAP (small scales collapse)")
        else:
            y = np.array(summary["methods"][name]["cl_in_ratio_mean"])
            ye = np.array(summary["methods"][name]["cl_in_ratio_sem"])
            ax.errorbar(ells_b, y, yerr=ye, color=col, ls=ls, marker=mk, ms=3.5, label=name)
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.axhspan(0.95, 1.05, color="gray", alpha=0.12)
    ax.axvline(ell_eq, color="gray", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.35)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$\langle \hat{C}_\ell^{\rm in} \rangle / C_\ell^{\rm theory}$")
    ax.set_title("Inside-mask power spectrum (small scales $\\ell > 150$)")
    ax.legend(loc="lower left")

    # Panel 4: Outside-mask power spectrum ratio
    ax = axes[1, 1]
    for name in ["Unconstrained", "LN-RTO", "G-RTO->LN", "HR-masked-resid", "HR-masked", "LN-MAP"]:
        col, ls, mk = palette[name]
        if name == "LN-MAP":
            y = np.array(modes_dict["LN-MAP"]["cl_out_ratio"])
            ax.plot(ells_b, y, color=col, ls=ls, marker=mk, ms=3.8, label="LN-MAP (collapses outside)")
        else:
            y = np.array(summary["methods"][name]["cl_out_ratio_mean"])
            ye = np.array(summary["methods"][name]["cl_out_ratio_sem"])
            ax.errorbar(ells_b, y, yerr=ye, color=col, ls=ls, marker=mk, ms=3.5, label=name)
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.axhspan(0.95, 1.05, color="gray", alpha=0.12)
    ax.axvline(ell_eq, color="gray", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.35)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$\langle \hat{C}_\ell^{\rm out} \rangle / C_\ell^{\rm theory}$")
    ax.set_title("Outside-mask power spectrum (zero-pull check)")
    ax.legend(loc="lower right")

    fig.suptitle(
        f"Masked lognormal conditioning diagnostics (nside={nside}, lmax={lmax}, N={n_ens}, f_sky={f_sky:.2f}, SNR=1 @ l={ell_eq})",
    )
    fig.tight_layout()
    fig.savefig(DOCS_DIR / f"condition_diagnostics_nside{nside}.png")
    plt.close(fig)

    return summary


def plot_skewness_zoomed(res256: dict, res512: dict):
    """Cleanly scaled one-point skewness comparison (annotating LN-MAP outside-mask blowup)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    order = ["Unconstrained", "G-RTO->LN", "LN-RTO", "HR-masked-resid", "HR-masked", "LN-MAP"]
    x = np.arange(len(order))
    width = 0.35

    for ax, res, ymax, title in [
        (axes[0], res256, 0.38, f"One-point skewness (nside=256, N={res256['n_ens']})"),
        (axes[1], res512, 0.50, f"One-point skewness (nside=512, N={res512['n_ens']})"),
    ]:
        vals_in, errs_in, vals_out, errs_out = [], [], [], []
        for m in order:
            if m == "LN-MAP":
                vals_in.append(res["modes"]["LN-MAP"]["skew_in"])
                errs_in.append(0.0)
                vals_out.append(min(res["modes"]["LN-MAP"]["skew_out"], ymax * 0.96))
                errs_out.append(0.0)
            else:
                vals_in.append(res["methods"][m]["skew_in_mean"])
                errs_in.append(res["methods"][m]["skew_in_sem"])
                vals_out.append(res["methods"][m]["skew_out_mean"])
                errs_out.append(res["methods"][m]["skew_out_sem"])
        ax.bar(x - width / 2, vals_in, width, yerr=errs_in, capsize=3, color="C0", alpha=0.85, label="Inside mask")
        bars_out = ax.bar(x + width / 2, vals_out, width, yerr=errs_out, capsize=3, color="C1", alpha=0.85, label="Outside mask")
        # Hatch and annotate the clipped LN-MAP outside-mask bar
        bars_out[-1].set_hatch("//")
        bars_out[-1].set_alpha(0.55)
        raw_out = res["modes"]["LN-MAP"]["skew_out"]
        ax.text(
            x[-1] + width / 2,
            ymax * 0.91,
            f"off-scale\n({raw_out:.2f})",
            ha="center",
            va="top",
            color="C3",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="C3", alpha=0.9),
        )
        ref_skew = res["methods"]["Unconstrained"]["skew_full_mean"]
        ax.axhline(ref_skew, color="k", ls="--", label=f"Unconstrained ({ref_skew:.3f})")
        ax.set_ylim(0.0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=20, ha="right")
        ax.set_ylabel(r"One-point skewness $\mu_3 / \sigma^3$")
        ax.set_title(title)
        ax.legend(loc="lower left")
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(DOCS_DIR / "condition_skewness.png")
    plt.close(fig)


def main():
    t_start = time.perf_counter()
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    print(f"Running condition validation & benchmarks with nthreads={nthreads}", flush=True)

    setup_hr = setup_planck_shells(128, n_shells=5, ncorr=3, z_source=1.5, nthreads=nthreads)
    hr_res = run_hr_validation(setup_hr)
    print("HR validation:", json.dumps(hr_res, indent=2), flush=True)

    res256 = run_masked_experiment(nside=256, lmax=512, n_ens=20, nthreads=nthreads, seed_truth=2026, maxiter=80)
    res512 = run_masked_experiment(nside=512, lmax=1024, n_ens=8, nthreads=nthreads, seed_truth=2027, maxiter=80)
    plot_skewness_zoomed(res256, res512)

    out = {
        "nthreads": nthreads,
        "total_wall_s": time.perf_counter() - t_start,
        "hr_validation": hr_res,
        "masked_nside256": res256,
        "masked_nside512": res512,
    }
    out_path = RESULTS_DIR / "condition_metrics.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved metrics to {out_path} (total wall={out['total_wall_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
