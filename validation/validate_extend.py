"""Validate `narcissus.fields.extend` against `glass.ext.extend` and CMB-lensing theory.

Produces `validation/results/extend_validation.json` and `docs/figures/extend_validation.png`:
  1. Single-step map-for-map parity against `glass.ext.extend.sampler.generate_next_shell_conditional`
     using identical Gaussian spectra, base alms, and standard-normal draws (`lmin=2`, `ridge=1e-2`),
     plus comparison of `ridge=0.0` (exact) vs `ridge=1e-2`.
  2. Ensemble validation (24 realisations, `nside=256`, `lmax=512`, CAMB `delta_tot`):
     10 base shells (`z = 0..2`) plus 12 scale-factor-spaced extension shells (`z = 2..1090`),
     comparing `kappa_CMB` auto-spectrum and cross-spectra with the last base shell against
     discrete Born theory and against the uncorrelated Gaussian tail in `narcissus.fields.cmb`.
  3. Reverse-mode gradients against central finite differences (`nside=16`, `lmax=24`).
  4. Wall-time and peak-RSS comparison against `glass.ext.extend` at `nside=256` (`lmax=512`)
     and `nside=512` (`lmax=1024`), 2 threads.

Run with:
    OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \\
        .venv/bin/python validation/validate_extend.py
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import camb
import glass
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib
from cosmology.compat.camb import Cosmology

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import cmb, extend, lensing, lognormal, sht

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NTHREADS = int(os.environ.get("OMP_NUM_THREADS", "2"))
Z_CMB = 1090.0

EXTEND_REPO = Path(
    os.environ.get(
        "GLASS_EXT_EXTEND_DIR",
        "/mnt/cail/tmp/narcissus-builds/lightcone-extras/glass.ext.extend",
    )
)


def _import_glass_extend():
    if str(EXTEND_REPO) not in sys.path:
        sys.path.insert(0, str(EXTEND_REPO))
    from glass.ext.extend import sampler as gex_sampler

    return gex_sampler


def _cls_matrix_to_glass_list(cls: np.ndarray) -> list[np.ndarray]:
    n = cls.shape[0]
    return [cls[i, j].copy() for i in range(n) for j in range(i, -1, -1)]


def _synthetic_cls(n_shells: int, lmax: int, amp: float = 1e-4, rho: float = 0.65) -> np.ndarray:
    ell = np.arange(lmax + 1, dtype=np.float64)
    auto = amp * (30.0 / (ell + 30.0)) ** 1.4
    auto[:2] = 0.0
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            cls[i, j] = auto * (rho ** abs(i - j)) * (0.95 ** (0.5 * (i + j)))
    return cls


def check_parity(gex_sampler) -> dict:
    """Compare one conditional draw against `glass.ext.extend` with identical random numbers."""
    nside = 64
    lmax = 128
    k_base = 3
    gls = _synthetic_cls(k_base + 1, lmax)
    gls_list = _cls_matrix_to_glass_list(gls)

    rng = np.random.default_rng(123)
    base_maps = []
    base_alms = []
    for i in range(k_base):
        alm = hp.synalm(gls[i, i], lmax=lmax, new=True)
        m = hp.alm2map(alm, nside=nside, lmax=lmax)
        base_maps.append(m)
        base_alms.append(alm)

    # Record exact random numbers drawn by glass.ext.extend's np.random.standard_normal
    # in its ell loop (ell = 2..lmax), and pack them into narcissus's m-major real_to_complex_alm order.
    np.random.seed(999)
    z_by_ell = {ell: np.random.standard_normal(2 * ell + 1) for ell in range(2, lmax + 1)}

    np.random.seed(999)
    gex_map = gex_sampler.generate_next_shell_conditional(
        base_maps, gls_list, list(range(k_base + 1)), previous_alms=base_alms
    )

    # Build matching complex unit-variance alm in HEALPix m-major order
    u_alm = np.zeros(hp.Alm.getsize(lmax), dtype=np.complex128)
    for ell in range(2, lmax + 1):
        z = z_by_ell[ell]
        m_all = np.arange(ell + 1)
        idx = hp.Alm.getidx(lmax, ell, m_all)
        u_alm[idx[0]] = z[0]
        u_alm[idx[1:]] = (z[1::2] + 1j * z[2::2]) / np.sqrt(2.0)
    m0 = u_alm[: lmax + 1].real
    mp = u_alm[lmax + 1 :]
    mp_real = np.empty(2 * len(mp), dtype=np.float64)
    mp_real[0::2] = mp.real * np.sqrt(2.0)
    mp_real[1::2] = mp.imag * np.sqrt(2.0)
    real_latent = jnp.asarray(np.concatenate([m0, mp_real]))[None, :]

    narc_alm = extend.extend_gaussian_alms(
        jnp.asarray(np.stack(base_alms, axis=0)),
        jnp.asarray(gls),
        real_latent,
        lmax=lmax,
        lmin=2,
        ncorr=k_base,
        ridge=1e-2,
    )[0]
    narc_map = np.asarray(sht.alm2map(narc_alm, nside, lmax=lmax, spin=0, nthreads=NTHREADS))
    narc_map_hp = hp.alm2map(np.asarray(narc_alm), nside=nside, lmax=lmax)

    rel_rms_ducc = float(np.sqrt(np.mean((narc_map - gex_map) ** 2) / np.mean(gex_map**2)))
    rel_rms_hp = float(np.sqrt(np.mean((narc_map_hp - gex_map) ** 2) / np.mean(gex_map**2)))

    # Conditional mean parity (zero innovation) and ridge=0 vs ridge=1e-2 gain diff
    z_zero = jnp.zeros_like(real_latent)
    mu_ridge = extend.extend_gaussian_alms(
        jnp.asarray(np.stack(base_alms, axis=0)),
        jnp.asarray(gls),
        z_zero,
        lmax=lmax,
        lmin=2,
        ncorr=k_base,
        ridge=1e-2,
    )[0]
    mu_exact = extend.extend_gaussian_alms(
        jnp.asarray(np.stack(base_alms, axis=0)),
        jnp.asarray(gls),
        z_zero,
        lmax=lmax,
        lmin=2,
        ncorr=k_base,
        ridge=0.0,
    )[0]
    ridge_shift = float(
        np.linalg.norm(np.asarray(mu_ridge - mu_exact)) / np.linalg.norm(np.asarray(mu_exact))
    )

    # Also check gaussianize_shells
    delta = np.expm1(base_maps[0] - 0.5 * np.var(base_maps[0]))
    g_gex = gex_sampler.gaussian_from_shell(delta, 1.0)
    g_gex = g_gex - np.mean(g_gex)
    g_narc = np.asarray(extend.gaussianize_shells(delta[None, :], shifts=1.0))[0]
    gauss_rel_rms = float(np.sqrt(np.mean((g_narc - g_gex) ** 2) / np.mean(g_gex**2)))

    # Check scale_factor_grid
    zg_gex = gex_sampler.scale_factor_grid(2.0, 1100.0, num=50)
    zg_narc = extend.scale_factor_grid(2.0, 1100.0, 50)
    zgrid_max_rel = float(np.max(np.abs(zg_narc - zg_gex) / zg_gex))

    # Check window_sizes_from_chi against produce.py logic
    chi = np.linspace(100.0, 9000.0, 20)
    ws = extend.window_sizes_from_chi(chi, n_base=5, delta_chi=1200.0)

    print(
        f"[parity] map rel_rms (via healpy alm2map)={rel_rms_hp:.3e}, "
        f"(via ducc0 alm2map)={rel_rms_ducc:.3e}, "
        f"gaussianize={gauss_rel_rms:.3e}, zgrid={zgrid_max_rel:.3e}, "
        f"ridge=1e-2 vs 0 mean shift={ridge_shift:.3e}"
    )
    return {
        "nside": nside,
        "lmax": lmax,
        "k_base": k_base,
        "map_rel_rms_healpy": rel_rms_hp,
        "map_rel_rms_ducc0": rel_rms_ducc,
        "gaussianize_rel_rms": gauss_rel_rms,
        "scale_factor_grid_max_rel": zgrid_max_rel,
        "ridge_1e2_vs_0_mean_rel_diff": ridge_shift,
        "sample_window_sizes": list(ws[:5]),
    }


def check_gradients() -> dict:
    nside = 16
    lmax = 24
    n_base, n_ext = 2, 2
    cls0 = jnp.asarray(_synthetic_cls(n_base + n_ext, lmax, amp=4e-4, rho=0.5))
    shifts0 = jnp.array([1.0, 1.3, 1.0, 1.2], dtype=jnp.float64)
    k1, k2, k3 = jax.random.split(jax.random.key(3), 3)
    base0 = lognormal.lognormal_shells(
        cls0[:n_base, :n_base],
        lognormal.white_noise_latents(k1, lmax, shape=(n_base,), dtype=jnp.float64),
        nside=nside,
        lmax=lmax,
        shifts=shifts0[:n_base],
        nthreads=NTHREADS,
    )
    z0 = lognormal.white_noise_latents(k2, lmax, shape=(n_ext,), dtype=jnp.float64)
    w = jax.random.normal(k3, (n_ext, 12 * nside**2), dtype=jnp.float64)

    def loss(a_base, a_cls, a_shift, a_z):
        ext = extend.extend_shells(
            a_base * base0,
            a_cls * cls0,
            a_z * z0,
            nside=nside,
            shifts=a_shift * shifts0,
            lmax=lmax,
            lmin=2,
            ncorr=2,
            ridge=1e-4,
            nthreads=NTHREADS,
        )
        return jnp.sum(ext * w)

    names = ["base_shells", "shell_cls", "shifts", "latents"]
    p0 = (1.0, 1.0, 1.0, 1.0)
    grads = jax.grad(loss, argnums=(0, 1, 2, 3))(*p0)
    eps = 1e-6
    rel_errs = {}
    for i, name in enumerate(names):
        pp, pm = list(p0), list(p0)
        pp[i] += eps
        pm[i] -= eps
        fd = (float(loss(*pp)) - float(loss(*pm))) / (2.0 * eps)
        ad = float(grads[i])
        rel = abs(ad - fd) / max(abs(fd), 1e-12)
        rel_errs[name] = rel
        print(f"[grad] {name}: ad={ad:.10e}, fd={fd:.10e}, rel_err={rel:.3e}")
    return {"nside": nside, "lmax": lmax, "rel_err": rel_errs}


def check_cmb_ensemble() -> tuple[dict, dict]:
    """Compare conditional extension vs uncorrelated Gaussian tail on CAMB shells."""
    nside = 256
    lmax = 512
    n_real = 24
    ncorr = 4
    ncorr_full_below_ell = 50
    z_split = 2.0

    pars = camb.set_params(
        H0=67.66,
        ombh2=0.02242,
        omch2=0.11933,
        mnu=0.06,
        num_massive_neutrinos=1,
        omk=0.0,
        ns=0.9665,
        As=2.105e-9,
        tau=0.0561,
        halofit_version="mead2020",
    )
    pars.set_for_lmax(lmax, lens_potential_accuracy=1)
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)

    # 10 base shells to z=2.0 (~520 Mpc thick) + 12 extension shells z=2.0..1090 uniform in a
    chi_split = float(bg.comoving_radial_distance(z_split))
    chi_base_edges = np.linspace(0.0, chi_split, 11)
    z_base_edges = np.asarray(bg.redshift_at_comoving_radial_distance(chi_base_edges))
    z_base_edges[0] = 0.0
    z_base_edges[-1] = z_split
    z_ext_edges = extend.scale_factor_grid(z_split, Z_CMB, 12)
    z_edges = np.concatenate([z_base_edges[:-1], z_ext_edges])

    raw_shells = glass.tophat_windows(z_edges)
    shells = [
        w
        if len(w.za) <= 401
        else glass.RadialWindow(np.linspace(w.za[0], w.za[-1], 401), np.ones(401), w.zeff)
        for w in raw_shells
    ]
    n_base = len(z_base_edges) - 1
    n_ext = len(z_ext_edges) - 1
    n_total = n_base + n_ext
    print(f"[cmb] computing CAMB delta_tot spectra for {n_total} shells (base={n_base}, ext={n_ext})...")
    t0 = time.perf_counter()
    cls_full = np.asarray(
        lensing.camb_matter_shell_cls(
            pars, lmax, shells, target="delta_tot", limber=True, limber_lmin=100
        ),
        dtype=np.float64,
    )
    print(f"[cmb] CAMB spectra done in {time.perf_counter() - t0:.1f}s")

    # Geometry and Born CMB weights
    z_eff = np.array([w.zeff for w in shells], dtype=np.float64)
    w_lens = np.array(
        [float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells],
        dtype=np.float64,
    )
    chi = np.array(
        [cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff],
        dtype=np.float64,
    )
    h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff], dtype=np.float64)
    chi_cmb = float(cosmo.transverse_comoving_distance(Z_CMB) / cosmo.hubble_distance)
    omega_m0 = float(cosmo.Omega_m0)
    w_cmb = np.asarray(
        lensing.born_cmb_weights(
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            chi_cmb,
            omega_m0,
        )
    )

    # Discrete Born theory spectra
    idx = np.arange(n_total)
    keep_band = (np.abs(idx[:, None] - idx[None, :]) <= ncorr)[:, :, None] | (
        np.arange(lmax + 1)[None, None, :] < ncorr_full_below_ell
    )
    cls_eff = np.where(keep_band, cls_full, 0.0)
    cl_kk_theory = np.einsum("i,j,ijl->l", w_cmb, w_cmb, cls_eff)
    cl_kk_base_theory = np.einsum("i,j,ijl->l", w_cmb[:n_base], w_cmb[:n_base], cls_eff[:n_base, :n_base])
    cl_tail = np.asarray(
        cmb.tail_power_spectrum(
            jnp.asarray(cl_kk_theory),
            jnp.asarray(cls_full[:n_base, :n_base]),
            jnp.asarray(w_cmb[:n_base]),
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full_below_ell,
        )
    )

    # Cross-spectrum with the last base shell (z ~ 1.88) and the second-to-last (z ~ 1.65)
    last = n_base - 1
    prev = n_base - 2
    cl_kd_last_theory = np.einsum("i,il->l", w_cmb, cls_eff[:, last, :])
    cl_kd_last_base_only = np.einsum("i,il->l", w_cmb[:n_base], cls_eff[:n_base, last, :])
    cl_kext_d_last_theory = np.einsum("i,il->l", w_cmb[n_base:], cls_eff[n_base:, last, :])
    cl_kd_prev_theory = np.einsum("i,il->l", w_cmb, cls_eff[:, prev, :])

    # Solve Gaussian spectra once
    t0 = time.perf_counter()
    gls_full = lognormal.solve_gaussian_spectra(
        jnp.asarray(cls_full),
        shifts=1.0,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        nthreads=NTHREADS,
    )
    gls_full, _ = lognormal.ensure_positive_definite(gls_full, floor=1e-4)
    var_all = lognormal.cl2var(jnp.diagonal(gls_full, axis1=0, axis2=1).T)
    print(f"[cmb] Gaussian spectrum solve done in {time.perf_counter() - t0:.2f}s")

    # Run ensemble
    kk_ext = np.zeros((n_real, lmax + 1))
    kk_tail = np.zeros((n_real, lmax + 1))
    kk_base = np.zeros((n_real, lmax + 1))
    kd_last_ext = np.zeros((n_real, lmax + 1))
    kd_last_tail = np.zeros((n_real, lmax + 1))
    kext_d_last = np.zeros((n_real, lmax + 1))
    ktail_d_last = np.zeros((n_real, lmax + 1))
    kd_prev_ext = np.zeros((n_real, lmax + 1))
    kd_prev_tail = np.zeros((n_real, lmax + 1))

    t0 = time.perf_counter()
    master_key = jax.random.key(2026)
    for r in range(n_real):
        kb, ke, kt = jax.random.split(jax.random.fold_in(master_key, r), 3)
        zb = lognormal.white_noise_latents(kb, lmax, shape=(n_base,), dtype=jnp.float64)
        base_alms = lognormal.correlate_latents(
            gls_full[:n_base, :n_base], zb, lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell
        )
        base_shells = lognormal.gaussian_alms_to_lognormal_shells(
            base_alms, var_all[:n_base], nside, lmax=lmax, shifts=1.0, nthreads=NTHREADS
        )

        # Conditional extension from base maps (full round-trip through gaussianize + map2alm)
        base_g = extend.gaussianize_shells(base_shells, shifts=1.0)
        base_g_alms = jnp.stack(
            [sht.map2alm(base_g[i], lmax, spin=0, niter=3, nthreads=NTHREADS) for i in range(n_base)],
            axis=0,
        )
        ze = lognormal.white_noise_latents(ke, lmax, shape=(n_ext,), dtype=jnp.float64)
        ext_alms = extend.extend_gaussian_alms(
            base_g_alms,
            gls_full,
            ze,
            lmax=lmax,
            lmin=0,
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full_below_ell,
            ridge=0.0,
        )
        ext_shells = lognormal.gaussian_alms_to_lognormal_shells(
            ext_alms, var_all[n_base:], nside, lmax=lmax, shifts=1.0, nthreads=NTHREADS
        )

        kappa_b = np.asarray(jnp.tensordot(jnp.asarray(w_cmb[:n_base]), base_shells, axes=(0, 0)))
        kappa_e = np.asarray(jnp.tensordot(jnp.asarray(w_cmb[n_base:]), ext_shells, axes=(0, 0)))
        kappa_t = np.asarray(
            cmb.gaussian_map(jnp.asarray(cl_tail), nside, key=kt, lmax=lmax, nthreads=NTHREADS)
        )
        d_last = np.asarray(base_shells[last])
        d_prev = np.asarray(base_shells[prev])

        alm_b = hp.map2alm(kappa_b, lmax=lmax)
        alm_e = hp.map2alm(kappa_e, lmax=lmax)
        alm_t = hp.map2alm(kappa_t, lmax=lmax)
        alm_dl = hp.map2alm(d_last, lmax=lmax)
        alm_dp = hp.map2alm(d_prev, lmax=lmax)

        kk_base[r] = hp.alm2cl(alm_b)
        kk_ext[r] = hp.alm2cl(alm_b + alm_e)
        kk_tail[r] = hp.alm2cl(alm_b + alm_t)
        kd_last_ext[r] = hp.alm2cl(alm_b + alm_e, alm_dl)
        kd_last_tail[r] = hp.alm2cl(alm_b + alm_t, alm_dl)
        kext_d_last[r] = hp.alm2cl(alm_e, alm_dl)
        ktail_d_last[r] = hp.alm2cl(alm_t, alm_dl)
        kd_prev_ext[r] = hp.alm2cl(alm_b + alm_e, alm_dp)
        kd_prev_tail[r] = hp.alm2cl(alm_b + alm_t, alm_dp)

    print(f"[cmb] {n_real} realisations done in {time.perf_counter() - t0:.1f}s")

    def band_ratio(samples, theory, l0, l1):
        ells = np.arange(l0, l1 + 1)
        wt = 2.0 * ells + 1.0
        mean_r = np.sum(wt * samples.mean(axis=0)[l0 : l1 + 1]) / np.sum(wt * theory[l0 : l1 + 1])
        per_r = np.sum(wt[None, :] * samples[:, l0 : l1 + 1], axis=1) / np.sum(wt * theory[l0 : l1 + 1])
        err_r = float(np.std(per_r, ddof=1) / np.sqrt(len(per_r)))
        return float(mean_r), err_r

    summary = {
        "nside": nside,
        "lmax": lmax,
        "n_real": n_real,
        "n_base": n_base,
        "n_ext": n_ext,
        "z_split": z_split,
        "z_last_base": float(z_eff[last]),
        "z_prev_base": float(z_eff[prev]),
        "kk_ext_over_theory_20_500": band_ratio(kk_ext, cl_kk_theory, 20, 500),
        "kk_tail_over_theory_20_500": band_ratio(kk_tail, cl_kk_theory, 20, 500),
        "kk_base_over_theory_20_500": band_ratio(kk_base, cl_kk_theory, 20, 500),
        "kd_last_ext_over_theory_20_500": band_ratio(kd_last_ext, cl_kd_last_theory, 20, 500),
        "kd_last_tail_over_theory_20_500": band_ratio(kd_last_tail, cl_kd_last_theory, 20, 500),
        "kd_last_ext_over_theory_20_100": band_ratio(kd_last_ext, cl_kd_last_theory, 20, 100),
        "kd_last_tail_over_theory_20_100": band_ratio(kd_last_tail, cl_kd_last_theory, 20, 100),
        "kext_d_last_over_theory_20_150": band_ratio(kext_d_last, cl_kext_d_last_theory, 20, 150),
        "ktail_d_last_over_theory_20_150": band_ratio(ktail_d_last, cl_kext_d_last_theory, 20, 150),
        "kd_prev_ext_over_theory_20_500": band_ratio(kd_prev_ext, cl_kd_prev_theory, 20, 500),
        "kd_prev_tail_over_theory_20_500": band_ratio(kd_prev_tail, cl_kd_prev_theory, 20, 500),
    }
    for k, v in summary.items():
        if isinstance(v, tuple):
            print(f"[cmb] {k}: {v[0]:.4f} +/- {v[1]:.4f}")

    curves = {
        "lmax": lmax,
        "cl_kk_theory": cl_kk_theory,
        "cl_kd_last_theory": cl_kd_last_theory,
        "cl_kd_last_base_only": cl_kd_last_base_only,
        "cl_kext_d_last_theory": cl_kext_d_last_theory,
        "kk_ext": kk_ext,
        "kk_tail": kk_tail,
        "kk_base": kk_base,
        "kd_last_ext": kd_last_ext,
        "kd_last_tail": kd_last_tail,
        "kext_d_last": kext_d_last,
        "ktail_d_last": ktail_d_last,
        "z_last_base": float(z_eff[last]),
        "z_split": z_split,
    }
    return summary, curves


def _measure_subprocess_rss(code: str) -> float:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip().splitlines()[-1])


def benchmark_speed(gex_sampler) -> dict:
    """Compare wall time and isolated-subprocess peak RSS for 8 extension shells, K=4."""
    results = {}
    for nside in (256, 512):
        lmax = 2 * nside
        k_base = 4
        n_ext = 8
        gls = _synthetic_cls(k_base + n_ext, lmax)
        gls_list = _cls_matrix_to_glass_list(gls)
        base_alms = [hp.synalm(gls[i, i], lmax=lmax, new=True) for i in range(k_base)]
        base_maps = [hp.alm2map(a, nside=nside, lmax=lmax) for a in base_alms]
        gls_j = jnp.asarray(gls)
        base_alms_j = jnp.asarray(np.stack(base_alms, axis=0))
        var_ext = lognormal.cl2var(jnp.diagonal(gls_j[k_base:, k_base:], axis1=0, axis2=1).T)
        z_ext = lognormal.white_noise_latents(jax.random.key(0), lmax, shape=(n_ext,), dtype=jnp.float64)

        # Warmup narcissus
        _a = extend.extend_gaussian_alms(base_alms_j, gls_j, z_ext, lmax=lmax, lmin=2, ncorr=k_base, ridge=1e-2)
        _m = lognormal.gaussian_alms_to_lognormal_shells(_a, var_ext, nside, lmax=lmax, nthreads=NTHREADS)
        _m.block_until_ready()

        # Time narcissus (alm conditioning + synthesis + exp)
        t0 = time.perf_counter()
        a_out = extend.extend_gaussian_alms(base_alms_j, gls_j, z_ext, lmax=lmax, lmin=2, ncorr=k_base, ridge=1e-2)
        m_out = lognormal.gaussian_alms_to_lognormal_shells(a_out, var_ext, nside, lmax=lmax, nthreads=NTHREADS)
        m_out.block_until_ready()
        t_narc = time.perf_counter() - t0

        # Time glass.ext.extend (sequential generate_next_shell_conditional + shell_alm + exp)
        t0 = time.perf_counter()
        win_maps = list(base_maps)
        win_alms = list(base_alms)
        for e in range(n_ext):
            s = k_base + e
            step_idx = list(range(s - k_base, s + 1))
            g = gex_sampler.generate_next_shell_conditional(
                win_maps[-k_base:], gls_list, step_idx, previous_alms=win_alms[-k_base:]
            )
            win_maps.append(g)
            win_alms.append(gex_sampler.shell_alm(g, gls_list))
            _d = np.expm1(g - 0.5 * float(var_ext[e]))
        t_gex = time.perf_counter() - t0

        rss_narc = _measure_subprocess_rss(
            f"import resource, jax, jax.numpy as jnp, numpy as np\n"
            f"jax.config.update('jax_enable_x64', True)\n"
            f"from narcissus.fields import extend, lognormal, sht\n"
            f"nside, lmax, kb, ne = {nside}, {lmax}, {k_base}, {n_ext}\n"
            f"ell = np.arange(lmax+1, dtype=np.float64); auto = 1e-4*(30/(ell+30))**1.4; auto[:2]=0\n"
            f"gls = jnp.asarray([[auto*(0.65**abs(i-j)) for j in range(kb+ne)] for i in range(kb+ne)])\n"
            f"zb = lognormal.white_noise_latents(jax.random.key(1), lmax, (kb,), dtype=jnp.float64)\n"
            f"ba = lognormal.correlate_latents(gls[:kb,:kb], zb, lmax=lmax)\n"
            f"ze = lognormal.white_noise_latents(jax.random.key(0), lmax, (ne,), dtype=jnp.float64)\n"
            f"v = lognormal.cl2var(jnp.diagonal(gls[kb:,kb:], 0, 0, 1).T)\n"
            f"a = extend.extend_gaussian_alms(ba, gls, ze, lmax=lmax, lmin=2, ncorr=kb, ridge=1e-2)\n"
            f"m = lognormal.gaussian_alms_to_lognormal_shells(a, v, nside, lmax=lmax, nthreads={NTHREADS})\n"
            f"m.block_until_ready()\n"
            f"hwm = [l for l in open('/proc/self/status') if l.startswith('VmHWM:')][0].split()[1]\n"
            f"print(int(hwm) / 1024.0)\n"
        )
        rss_gex = _measure_subprocess_rss(
            f"import resource, sys, numpy as np, healpy as hp\n"
            f"sys.path.insert(0, {str(EXTEND_REPO)!r})\n"
            f"from glass.ext.extend import sampler as gs\n"
            f"nside, lmax, kb, ne = {nside}, {lmax}, {k_base}, {n_ext}\n"
            f"ell = np.arange(lmax+1, dtype=np.float64); auto = 1e-4*(30/(ell+30))**1.4; auto[:2]=0\n"
            f"gls = np.array([[auto*(0.65**abs(i-j)) for j in range(kb+ne)] for i in range(kb+ne)])\n"
            f"gl_list = [gls[i,j].copy() for i in range(kb+ne) for j in range(i,-1,-1)]\n"
            f"ba = [hp.synalm(gls[i,i], lmax=lmax, new=True) for i in range(kb)]\n"
            f"bm = [hp.alm2map(a, nside=nside, lmax=lmax) for a in ba]\n"
            f"for e in range(ne):\n"
            f"  g = gs.generate_next_shell_conditional(bm[-kb:], gl_list, list(range(e, kb+e+1)), previous_alms=ba[-kb:])\n"
            f"  bm.append(g); ba.append(gs.shell_alm(g, gl_list)); _ = np.expm1(g)\n"
            f"hwm = [l for l in open('/proc/self/status') if l.startswith('VmHWM:')][0].split()[1]\n"
            f"print(int(hwm) / 1024.0)\n"
        )

        results[f"nside_{nside}"] = {
            "nside": nside,
            "lmax": lmax,
            "k_base": k_base,
            "n_ext": n_ext,
            "narcissus_s": round(t_narc, 4),
            "glass_ext_extend_s": round(t_gex, 4),
            "speedup": round(t_gex / t_narc, 2),
            "narcissus_peak_rss_mb": round(rss_narc, 1),
            "glass_ext_extend_peak_rss_mb": round(rss_gex, 1),
        }
        print(
            f"[bench] nside={nside} lmax={lmax}: narcissus={t_narc:.3f}s (RSS {rss_narc:.0f} MB), "
            f"glass.ext.extend={t_gex:.3f}s (RSS {rss_gex:.0f} MB), speedup={t_gex/t_narc:.1f}x"
        )
    return results


def _bin_cl(ells: np.ndarray, cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc, yc = [], []
    w = 2.0 * ells + 1.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ells >= a) & (ells < b)
        if np.any(m):
            xc.append(np.sum(w[m] * ells[m]) / np.sum(w[m]))
            yc.append(np.sum(w[m] * cl[..., m], axis=-1) / np.sum(w[m]))
    return np.asarray(xc), np.asarray(yc)


def make_figure(curves: dict):
    lmax = curves["lmax"]
    ells = np.arange(lmax + 1, dtype=np.float64)
    edges = np.array([10, 20, 35, 55, 80, 110, 150, 200, 260, 340, 430, 513])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel 1: kappa_CMB auto / theory
    ax = axes[0]
    xc, th = _bin_cl(ells, curves["cl_kk_theory"], edges)
    for label, arr, color, marker in [
        ("Conditional extension", curves["kk_ext"], "C0", "o"),
        ("Uncorrelated tail (cmb)", curves["kk_tail"], "C1", "s"),
        ("Base only ($z \\leq 2$)", curves["kk_base"], "0.5", "^"),
    ]:
        _, vals = _bin_cl(ells, arr, edges)
        mu = vals.mean(axis=1) / th
        se = vals.std(axis=1, ddof=1) / np.sqrt(vals.shape[1]) / th
        ax.errorbar(xc, mu, yerr=se, fmt=marker + "-", label=label, color=color, ms=4, lw=1.3)
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_ylim(0.25, 1.15)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa} / C_\ell^{\kappa\kappa,\mathrm{theory}}$")
    ax.set_title(r"$\kappa_{\mathrm{CMB}}$ auto-spectrum")
    ax.legend(fontsize=8, loc="lower right")

    # Panel 2: kappa_CMB x delta_last_base / theory
    ax = axes[1]
    xc, th = _bin_cl(ells, curves["cl_kd_last_theory"], edges)
    _, th_base = _bin_cl(ells, curves["cl_kd_last_base_only"], edges)
    for label, arr, color, marker in [
        ("Conditional extension", curves["kd_last_ext"], "C0", "o"),
        ("Uncorrelated tail (cmb)", curves["kd_last_tail"], "C1", "s"),
    ]:
        _, vals = _bin_cl(ells, arr, edges)
        mu = vals.mean(axis=1) / th
        se = vals.std(axis=1, ddof=1) / np.sqrt(vals.shape[1]) / th
        ax.errorbar(xc, mu, yerr=se, fmt=marker + "-", label=label, color=color, ms=4, lw=1.3)
    ax.plot(xc, th_base / th, ":", color="C1", lw=1.1, label="Base-only theory")
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_ylim(0.4, 1.18)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa \delta_{\mathrm{last}}} / C_\ell^{\mathrm{theory}}$")
    ax.set_title(rf"$\kappa_{{\mathrm{{CMB}}}} \times \delta(z={curves['z_last_base']:.2f})$")
    ax.legend(fontsize=8, loc="lower right")

    # Panel 3: extension-only kappa_ext x delta_last_base
    ax = axes[2]
    edges_lo = np.array([10, 20, 35, 55, 80, 110, 150, 220, 320, 513])
    xc, th = _bin_cl(ells, curves["cl_kext_d_last_theory"], edges_lo)
    scale = xc * (xc + 1.0) / (2.0 * np.pi)
    ax.plot(xc, scale * th, "k--", lw=1.1, label="Cross-boundary theory")
    for label, arr, color, marker in [
        (r"$\kappa_{\mathrm{ext}} \times \delta_{\mathrm{last}}$", curves["kext_d_last"], "C0", "o"),
        (r"$\kappa_{\mathrm{tail}} \times \delta_{\mathrm{last}}$", curves["ktail_d_last"], "C1", "s"),
    ]:
        _, vals = _bin_cl(ells, arr, edges_lo)
        mu = scale * vals.mean(axis=1)
        se = scale * vals.std(axis=1, ddof=1) / np.sqrt(vals.shape[1])
        ax.errorbar(xc, mu, yerr=se, fmt=marker + "-", label=label, color=color, ms=4, lw=1.3)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$\ell(\ell+1) C_\ell / 2\pi$")
    ax.set_title(r"Extension-only $\times$ last base shell")
    ax.legend(fontsize=8, loc="upper right")

    for ax in axes:
        ax.set_xticks([10, 20, 50, 100, 200, 500])
        ax.xaxis.set_major_formatter(plt.ScalarFormatter())
        ax.xaxis.set_minor_formatter(plt.NullFormatter())

    fig.tight_layout()
    out_path = PLOTS_DIR / "extend_validation.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def main():
    gex_sampler = _import_glass_extend()
    out = {
        "nthreads": NTHREADS,
        "parity": check_parity(gex_sampler),
        "gradients": check_gradients(),
    }
    cmb_summary, curves = check_cmb_ensemble()
    out["cmb_ensemble"] = cmb_summary
    out["benchmark"] = benchmark_speed(gex_sampler)
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    make_figure(curves)
    res_path = RESULTS_DIR / "extend_validation.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[done] saved {res_path} (peak RSS {out['peak_rss_mb']} MB)")


if __name__ == "__main__":
    main()
